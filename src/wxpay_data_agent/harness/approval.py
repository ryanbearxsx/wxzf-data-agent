"""HITL Approval Manager with SQL SHA-256 binding and optimistic-lock anti-replay."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import ApprovalStatus, RunStatus, UserRole
from wxpay_data_agent.schemas.runtime import ApprovalTicket
from wxpay_data_agent.storage.sqlite_store import SqliteStateStore


def compute_sql_sha256(sql_text: str) -> str:
    """Compute canonical SHA-256 hash of AST-normalized SQL text."""
    normalized = " ".join(sql_text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class ApprovalDecisionResult(BaseModel):
    accepted: bool
    ticket: ApprovalTicket | None = None
    message: str


class ApprovalManager:
    """Coordinates HITL ticket creation, one-time approval/rejection, and safe resume."""

    def __init__(
        self,
        store: SqliteStateStore,
        ttl_seconds: int | None = None,
    ) -> None:
        self.store = store
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else get_settings().approval_ttl_seconds
        )

    def request_approval(
        self,
        run_id: str,
        checkpoint_id: str,
        requester_id: str,
        requester_role: UserRole,
        sql_text: str,
        estimated_rows: int,
        reason: str,
    ) -> ApprovalTicket:
        now = datetime.now(timezone.utc)
        ticket = ApprovalTicket(
            ticket_id=f"tkt_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            requester_id=requester_id,
            requester_role=requester_role,
            sql_text=sql_text,
            sql_sha256=compute_sql_sha256(sql_text),
            estimated_rows=estimated_rows,
            reason=reason,
            status=ApprovalStatus.PENDING,
            created_at=now,
            expires_at=now + timedelta(seconds=self.ttl_seconds),
        )
        self.store.create_approval_ticket(ticket)

        run = self.store.get_run(run_id)
        if run is not None:
            run.status = RunStatus.SUSPENDED_HITL
            run.updated_at = now
            self.store.upsert_run(run)

        return ticket

    def decide(
        self,
        ticket_id: str,
        approve: bool,
        approver_id: str,
        comment: str = "",
    ) -> ApprovalDecisionResult:
        target = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        ok = self.store.decide_approval_ticket(
            ticket_id=ticket_id,
            target_status=target,
            approver_id=approver_id,
            decision_comment=comment,
        )
        ticket = self.store.get_approval_ticket(ticket_id)
        if not ok:
            status_str = ticket.status.value if ticket else "NOT_FOUND"
            return ApprovalDecisionResult(
                accepted=False,
                ticket=ticket,
                message=f"Ticket {ticket_id} cannot transition (current status={status_str}).",
            )

        if not approve and ticket is not None:
            run = self.store.get_run(ticket.run_id)
            if run is not None:
                run.status = RunStatus.REJECTED
                run.error_message = f"Approval ticket {ticket_id} rejected by {approver_id}: {comment}"
                run.updated_at = datetime.now(timezone.utc)
                self.store.upsert_run(run)

        return ApprovalDecisionResult(
            accepted=True,
            ticket=ticket,
            message=f"Ticket {ticket_id} transitioned to {target.value}.",
        )

    def verify_and_consume_for_resume(
        self,
        ticket_id: str,
        checkpoint_id: str,
        sql_text: str,
    ) -> bool:
        """Verify ticket approval + SQL hash + checkpoint match and lock single-use consumption."""
        sql_sha = compute_sql_sha256(sql_text)
        ok = self.store.consume_approved_ticket(
            ticket_id=ticket_id,
            checkpoint_id=checkpoint_id,
            sql_sha256=sql_sha,
        )
        if ok:
            ticket = self.store.get_approval_ticket(ticket_id)
            if ticket is not None:
                run = self.store.get_run(ticket.run_id)
                if run is not None:
                    run.status = RunStatus.RESUMED
                    run.updated_at = datetime.now(timezone.utc)
                    self.store.upsert_run(run)
        return ok
