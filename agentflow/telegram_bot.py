"""Telegram bot interface for AgentFlow.

Listens for chat messages and slash commands, parses workflow requests,
runs them through the Orchestrator, and streams progress back to the
chat. Designed as a thin shell over the orchestrator core — all real
logic lives in agentflow.orchestrator.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agentflow.orchestrator import Orchestrator
from agentflow.parser import parse_natural_language, to_yaml
from agentflow.types import AgentTask, Workflow


log = logging.getLogger("agentflow.telegram")

WELCOME = (
    "*AgentFlow* — multi-agent workflow orchestrator\n\n"
    "Send any task and I'll plan a multi-agent workflow, run it, and stream "
    "progress back here.\n\n"
    "Commands:\n"
    "/agents — list available specialist agents\n"
    "/plan <task> — show the planned DAG without running it\n"
    "/run <task> — plan and execute immediately\n"
    "/cancel — cancel the running workflow\n"
)


class TelegramBot:
    def __init__(
        self,
        *,
        bot_token: str,
        orchestrator_factory,
        llm_client,
        parser_model: str = "gpt-4o-mini",
        allowed_user_ids: set[int] | None = None,
    ) -> None:
        self.bot_token = bot_token
        self.orchestrator_factory = orchestrator_factory
        self.llm_client = llm_client
        self.parser_model = parser_model
        self.allowed_user_ids = allowed_user_ids
        # chat_id -> currently running asyncio.Task
        self._active_runs: dict[int, asyncio.Task] = {}
        # awaiting approval responses keyed by callback data
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}

    def build_app(self):
        app = ApplicationBuilder().token(self.bot_token).build()
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_start))
        app.add_handler(CommandHandler("agents", self.cmd_agents))
        app.add_handler(CommandHandler("plan", self.cmd_plan))
        app.add_handler(CommandHandler("run", self.cmd_run))
        app.add_handler(CommandHandler("cancel", self.cmd_cancel))
        app.add_handler(CallbackQueryHandler(self.handle_callback))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))
        return app

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def _authorized(self, update: Update) -> bool:
        if self.allowed_user_ids is None:
            return True
        user = update.effective_user
        return user is not None and user.id in self.allowed_user_ids

    @staticmethod
    def _chat(update: Update):
        chat = update.effective_chat
        if chat is None:
            raise RuntimeError("update has no effective_chat")
        return chat

    @staticmethod
    def _user_id(update: Update) -> int | None:
        u = update.effective_user
        return u.id if u else None

    async def _reject(self, update: Update) -> None:
        if update.effective_chat:
            await update.effective_chat.send_message(
                "Not authorized. Add your Telegram user ID to ALLOWED_USERS to enable."
            )

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    async def cmd_start(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return await self._reject(update)
        await update.effective_chat.send_message(WELCOME, parse_mode="Markdown")

    async def cmd_agents(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return await self._reject(update)
        from agentflow.registry import all_specs
        lines = ["*Registered specialist agents:*\n"]
        for spec in all_specs():
            lines.append(f"• `{spec.name}` — {spec.description}")
        await update.effective_chat.send_message("\n".join(lines), parse_mode="Markdown")

    async def cmd_plan(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return await self._reject(update)
        request = " ".join(ctx.args) if ctx.args else ""
        if not request:
            await update.effective_chat.send_message("Usage: `/plan <task description>`", parse_mode="Markdown")
            return
        await self._show_plan(update, request)

    async def cmd_run(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return await self._reject(update)
        request = " ".join(ctx.args) if ctx.args else ""
        if not request:
            await update.effective_chat.send_message("Usage: `/run <task description>`", parse_mode="Markdown")
            return
        await self._plan_and_run(update, request)

    async def cmd_cancel(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            return await self._reject(update)
        chat_id = update.effective_chat.id
        active = self._active_runs.get(chat_id)
        if active and not active.done():
            active.cancel()
            await update.effective_chat.send_message("Workflow cancelled.")
        else:
            await update.effective_chat.send_message("No active workflow in this chat.")

    async def handle_message(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Treat any plain message as `/run <message>`."""
        if not self._authorized(update):
            return await self._reject(update)
        text = update.message.text or ""
        await self._plan_and_run(update, text)

    # ------------------------------------------------------------------
    # Workflow lifecycle
    # ------------------------------------------------------------------

    async def _show_plan(self, update: Update, request: str) -> None:
        await update.effective_chat.send_message("Planning workflow...")
        try:
            wf = await parse_natural_language(
                request, llm_client=self.llm_client, model=self.parser_model
            )
        except Exception as e:
            await update.effective_chat.send_message(f"Plan failed: `{e}`", parse_mode="Markdown")
            return
        yaml_text = to_yaml(wf)
        await update.effective_chat.send_message(
            f"*Plan:* {wf.name}\n```yaml\n{yaml_text}\n```",
            parse_mode="Markdown",
        )

    async def _plan_and_run(self, update: Update, request: str) -> None:
        chat_id = update.effective_chat.id
        if chat_id in self._active_runs and not self._active_runs[chat_id].done():
            await update.effective_chat.send_message(
                "A workflow is already running. Use /cancel first."
            )
            return

        await update.effective_chat.send_message("Planning workflow...")
        try:
            wf = await parse_natural_language(
                request, llm_client=self.llm_client, model=self.parser_model
            )
            wf.chat_id = chat_id
            wf.user_id = update.effective_user.id if update.effective_user else None
        except Exception as e:
            await update.effective_chat.send_message(f"Plan failed: `{e}`", parse_mode="Markdown")
            return

        await update.effective_chat.send_message(
            f"*Running* {wf.name} with {len(wf.tasks)} task(s)...",
            parse_mode="Markdown",
        )

        progress_cb = self._make_progress_callback(update)
        approval_cb = self._make_approval_callback(update)
        orch = self.orchestrator_factory(progress_cb, approval_cb)

        async def runner() -> None:
            try:
                result = await orch.run(wf)
                await update.effective_chat.send_message(
                    result.as_telegram_message(), parse_mode="Markdown"
                )
            except asyncio.CancelledError:
                await update.effective_chat.send_message("Workflow cancelled mid-flight.")
            except Exception as e:
                log.exception("workflow failed")
                await update.effective_chat.send_message(f"Workflow error: `{e}`", parse_mode="Markdown")

        self._active_runs[chat_id] = asyncio.create_task(runner())

    # ------------------------------------------------------------------
    # Progress + approval hooks
    # ------------------------------------------------------------------

    def _make_progress_callback(self, update: Update):
        async def cb(task: AgentTask, message: str) -> None:
            try:
                await update.effective_chat.send_message(f"`{message}`", parse_mode="Markdown")
            except Exception:
                pass
        return cb

    def _make_approval_callback(self, update: Update):
        async def cb(task: AgentTask) -> bool:
            future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
            cb_yes = f"approve:{task.id}:y"
            cb_no = f"approve:{task.id}:n"
            self._pending_approvals[cb_yes] = future
            self._pending_approvals[cb_no] = future

            kb = InlineKeyboardMarkup([
                [
                    InlineKeyboardButton("Approve", callback_data=cb_yes),
                    InlineKeyboardButton("Deny", callback_data=cb_no),
                ]
            ])
            await update.effective_chat.send_message(
                f"Approval needed for *{task.agent}*: {task.goal}",
                reply_markup=kb,
                parse_mode="Markdown",
            )
            try:
                return await asyncio.wait_for(future, timeout=300)
            except asyncio.TimeoutError:
                return False

        return cb

    async def handle_callback(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None or query.data is None:
            return
        await query.answer()
        future = self._pending_approvals.pop(query.data, None)
        if future and not future.done():
            decision = query.data.endswith(":y")
            future.set_result(decision)
            await query.edit_message_text(
                f"{'Approved' if decision else 'Denied'}: {query.data}"
            )
