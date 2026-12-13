# SPDX-License-Identifier: Apache-2.0
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

"""Step approval gates and compensation after a failed run."""

import asyncio

import pytest

from workflow_engine.client.stub_engine_client import StubWorkflowEngineClient
from workflow_engine.control.control_points import ControlPoint, EventCallback, EventType
from workflow_engine.core.executor import WorkflowExecutor
from workflow_engine.core.models import (
    ApprovalDecision, ApprovalPolicy, ApprovalRequest, BusinessFailure, JumpCondition,
    MessageContent, StepType, Task, TaskPhase, TaskResult, Workflow, WorkflowStep,
)
from workflow_engine.core.workflow_validator import find_workflow_errors


class _Recorder(EventCallback):
    def __init__(self):
        self.events = []

    def on_event(self, event_type, data):
        self.events.append((event_type, data))

    @property
    def types(self):
        return [event_type for event_type, _ in self.events]


class _CP(ControlPoint):
    """Records every request; fails tasks for agents in ``failing``; answers approvals."""

    def __init__(self, decisions=None, failing=(), failing_compensation=()):
        self.requests = []
        self.approval_requests = []
        self.decisions = dict(decisions or {})
        self.failing = set(failing)
        self.failing_compensation = set(failing_compensation)

    async def on_task(self, request):
        self.requests.append(request)
        if request.phase == TaskPhase.COMPENSATE and request.agent_name in self.failing_compensation:
            raise BusinessFailure("test.compensation_failed", f"{request.agent_name} could not undo")
        if request.phase == TaskPhase.EXECUTE and request.agent_name in self.failing:
            raise BusinessFailure("test.failed", f"{request.agent_name} failed")
        return MessageContent.text(f"{request.phase.value}:{request.instruction}")

    async def on_self_task(self, request):
        self.requests.append(request)
        return TaskResult.succeeded([f"local:{request.instruction}"])

    async def on_approval(self, request):
        self.approval_requests.append(request)
        decision = self.decisions[request.step_name]
        if isinstance(decision, BaseException):
            raise decision
        return decision


def _step(name, agents, nxt=(), layer=0, approval=None, compensation=(), step_type=StepType.ALL_SUCCESS):
    return WorkflowStep(
        name=name,
        subtasks=[Task(agent=agent, description=f"{name} by {agent}") for agent in agents],
        next=[JumpCondition(step=target) for target in nxt] or [JumpCondition(step="endNode")],
        layer=layer,
        approval=approval,
        compensation=[Task(agent=agent, description=f"undo {name} by {agent}") for agent in compensation],
        step_type=step_type,
    )


def _executed(cp):
    return [(r.step_name, r.agent_name) for r in cp.requests if r.phase == TaskPhase.EXECUTE]


def _compensated(cp):
    return [(r.step_name, r.agent_name) for r in cp.requests if r.phase == TaskPhase.COMPENSATE]


async def _run(workflow, cp, events=None):
    client = StubWorkflowEngineClient()
    executor = WorkflowExecutor(workflow, cp, client, event_callback=events, runtime_intent="change")
    return executor, await executor.run(), client


# ----------------------------------------------------------------------------- approval gates


@pytest.mark.asyncio
async def test_approved_gate_dispatches_the_requests_the_approver_saw():
    wf = Workflow(name="wf", steps=[
        _step("assess", ["a"], nxt=["apply"]),
        _step("apply", ["b", "c"], layer=1, approval=ApprovalPolicy(reason="changes live config")),
    ])
    cp = _CP(decisions={"apply": ApprovalDecision.approve("ops-lead", "window open")})
    events = _Recorder()
    executor, result, client = await _run(wf, cp, events)

    assert result.success, result.error
    (asked,) = cp.approval_requests
    assert isinstance(asked, ApprovalRequest)
    assert asked.reason == "changes live config"
    assert [t.agent_name for t in asked.tasks] == ["b", "c"]
    dispatched = [r for r in cp.requests if r.step_name == "apply"]
    assert [t.task_id for t in asked.tasks] == [r.task_id for r in dispatched]
    assert all(t.workflow_input == r.workflow_input for t, r in zip(asked.tasks, dispatched))
    assert asked.workflow_input.upstream_results[0].step_name == "assess"
    assert result.approvals == [{
        "step": "apply", "approved": True, "approver": "ops-lead",
        "reason": "window open", "error_code": "",
    }]
    assert result.compensations == [] and result.compensation_failed is False
    request_at = events.types.index(EventType.APPROVAL_REQUEST)
    resolved_at = events.types.index(EventType.APPROVAL_RESOLVED)
    first_apply_task = next(
        i for i, (kind, data) in enumerate(events.events)
        if kind == EventType.TASK_REQUEST and data["step"] == "apply"
    )
    assert request_at < resolved_at < first_apply_task
    assert all(r.phase == TaskPhase.EXECUTE for r in cp.requests)


@pytest.mark.asyncio
async def test_rejected_gate_sends_nothing_and_fails_with_the_approver_named():
    wf = Workflow(name="wf", steps=[
        _step("apply", ["b"], nxt=["verify"], approval=ApprovalPolicy()),
        _step("verify", ["v"], layer=1),
    ])
    cp = _CP(decisions={"apply": ApprovalDecision.reject("ops-lead", "freeze week")})
    events = _Recorder()
    executor, result, client = await _run(wf, cp, events)

    assert not result.success
    assert result.error == "Approval for step 'apply' was rejected by ops-lead: freeze week"
    assert cp.requests == [] and client.sent == []
    assert "apply" not in result.step_outputs and "verify" not in result.step_outputs
    assert result.approvals[0]["approved"] is False
    assert result.approvals[0]["error_code"] == "workflow.approval_rejected"
    (error,) = [data for kind, data in events.events if kind == EventType.ERROR and data.get("step")]
    assert error["error_code"] == "workflow.approval_rejected"


@pytest.mark.asyncio
async def test_missing_approval_handler_fails_closed():
    class NoApproval(ControlPoint):
        async def on_task(self, request):  # pragma: no cover - must not be reached
            raise AssertionError("an unapproved step was dispatched")

    wf = Workflow(name="wf", steps=[_step("apply", ["b"], approval=ApprovalPolicy())])
    executor, result, client = await _run(wf, NoApproval())

    assert not result.success
    assert result.approvals[0]["error_code"] == "workflow.approval_failed"
    assert "on_approval handler is required for apply" in result.error
    assert client.sent == []


@pytest.mark.asyncio
async def test_wrong_return_type_and_callback_errors_fail_closed():
    wf = Workflow(name="wf", steps=[_step("apply", ["b"], approval=ApprovalPolicy())])
    for answer in (True, RuntimeError("approval service down")):
        cp = _CP(decisions={"apply": answer})
        executor, result, client = await _run(wf, cp)
        assert not result.success
        assert result.approvals[0]["error_code"] == "workflow.approval_failed"
        assert result.approvals[0]["approver"] == ""
        assert client.sent == []


@pytest.mark.asyncio
async def test_unanswered_gate_times_out_closed():
    class Slow(_CP):
        async def on_approval(self, request):
            await asyncio.sleep(5)

    wf = Workflow(name="wf", steps=[
        _step("apply", ["b"], approval=ApprovalPolicy(timeout_seconds=0.05)),
    ])
    executor, result, client = await _run(wf, Slow())

    assert not result.success
    assert result.error == "Approval for step 'apply' timed out"
    assert result.approvals[0]["error_code"] == "workflow.approval_timeout"
    assert client.sent == []


# ------------------------------------------------------------------------------- compensation


def _chain(fail_agent="c", approval=None):
    return Workflow(name="wf", steps=[
        _step("prepare", ["a"], nxt=["apply"], compensation=["a"]),
        _step("audit", ["x"], nxt=["apply"]),  # no compensation declared
        _step("apply", ["b"], nxt=["verify"], layer=1, compensation=["b"], approval=approval),
        _step("verify", [fail_agent], layer=2),
    ])


@pytest.mark.asyncio
async def test_failure_compensates_completed_steps_newest_first():
    cp = _CP(failing={"c"})
    events = _Recorder()
    executor, result, client = await _run(_chain(), cp, events)

    assert not result.success
    assert result.error == "Step execution failed"
    assert _compensated(cp) == [("apply", "b"), ("prepare", "a")]
    undo_apply = next(r for r in cp.requests if r.phase == TaskPhase.COMPENSATE and r.step_name == "apply")
    assert undo_apply.instruction == "undo apply by b"
    assert undo_apply.workflow_input.runtime_intent == "change"
    (own,) = undo_apply.workflow_input.upstream_results
    assert own.step_name == "apply" and own.task_results[0].agent_name == "b"
    assert own.task_results[0].outputs == ("OK from b",)
    assert [r["status"] for r in result.compensations] == ["success", "success"]
    assert result.compensation_failed is False
    assert len({r["task_id"] for r in result.compensations}) == 2
    executed_ids = {r.task_id for r in cp.requests if r.phase == TaskPhase.EXECUTE}
    assert executed_ids.isdisjoint(r["task_id"] for r in result.compensations)
    kinds = events.types
    assert kinds.count(EventType.COMPENSATION_START) == 2
    assert kinds.count(EventType.COMPENSATION_TASK) == 2
    assert kinds.index(EventType.COMPENSATION_COMPLETE) < kinds.index(EventType.WORKFLOW_COMPLETE)
    assert max(i for i, k in enumerate(kinds) if k.startswith("compensation_")) < kinds.index(
        EventType.WORKFLOW_COMPLETE
    )


@pytest.mark.asyncio
async def test_successful_run_is_never_compensated():
    cp = _CP()
    events = _Recorder()
    executor, result, client = await _run(_chain(fail_agent="ok"), cp, events)

    assert result.success, result.error
    assert _compensated(cp) == []
    assert result.compensations == []
    assert not any(kind.startswith("compensation_") for kind in events.types)


@pytest.mark.asyncio
async def test_a_failed_compensation_does_not_stop_the_others_or_hide_the_failure():
    cp = _CP(failing={"c"}, failing_compensation={"b"})
    executor, result, client = await _run(_chain(), cp)

    assert not result.success
    assert result.error == "Step execution failed"
    assert _compensated(cp) == [("apply", "b"), ("prepare", "a")]
    by_step = {r["step"]: r for r in result.compensations}
    assert by_step["apply"]["status"] == "failed"
    assert by_step["apply"]["error_code"] == "test.compensation_failed"
    assert by_step["prepare"]["status"] == "success"
    assert result.compensation_failed is True


@pytest.mark.asyncio
async def test_rejected_gate_compensates_what_already_ran():
    cp = _CP(decisions={"apply": ApprovalDecision.reject("ops-lead")})
    executor, result, client = await _run(_chain(approval=ApprovalPolicy()), cp)

    assert not result.success
    assert result.error == "Approval for step 'apply' was rejected by ops-lead"
    assert ("apply", "b") not in _executed(cp)
    assert _compensated(cp) == [("prepare", "a")]


@pytest.mark.asyncio
async def test_partly_completed_step_is_compensated_but_an_empty_failure_is_not():
    wf = Workflow(name="wf", steps=[
        _step("prepare", ["a"], nxt=["apply"], compensation=["a"]),
        _step("apply", ["ok", "c"], layer=1, compensation=["b"]),
    ])
    cp = _CP(failing={"c"})
    executor, result, client = await _run(wf, cp)
    assert not result.success
    assert _compensated(cp) == [("apply", "b"), ("prepare", "a")]

    wf_nothing_done = Workflow(name="wf", steps=[
        _step("prepare", ["a"], nxt=["apply"], compensation=["a"]),
        _step("apply", ["c"], layer=1, compensation=["b"]),
    ])
    cp = _CP(failing={"c"})
    executor, result, client = await _run(wf_nothing_done, cp)
    assert _compensated(cp) == [("prepare", "a")]


@pytest.mark.asyncio
async def test_self_loop_compensation_runs_locally():
    wf = Workflow(name="wf", steps=[
        _step("snapshot", ["host"], nxt=["apply"], compensation=["host"], step_type=StepType.SELF_LOOP),
        _step("apply", ["c"], layer=1),
    ])
    cp = _CP(failing={"c"})
    executor, result, client = await _run(wf, cp)

    assert _compensated(cp) == [("snapshot", "host")]
    assert result.compensations[0]["outputs"] == ("local:undo snapshot by host",)
    assert all(agent != "host" for agent, _ in client.sent)


@pytest.mark.asyncio
async def test_unbuildable_compensation_task_is_recorded_as_failed():
    wf = Workflow(name="wf", steps=[
        WorkflowStep(name="prepare", subtasks=[Task(agent="a", description="prepare")],
                     next=[JumpCondition(step="apply")], compensation=[Task(agent="a", description="")]),
        _step("apply", ["c"], layer=1),
    ])
    cp = _CP(failing={"c"})
    executor, result, client = await _run(wf, cp)

    assert not result.success
    assert result.compensations[0]["status"] == "failed"
    assert result.compensations[0]["error_code"] == "workflow.execution_failed"
    assert result.compensation_failed is True


@pytest.mark.asyncio
async def test_cancelled_run_is_not_compensated():
    started = asyncio.Event()

    class Hang(_CP):
        async def on_task(self, request):
            if request.agent_name == "slow" and request.phase == TaskPhase.EXECUTE:
                started.set()
                await asyncio.sleep(5)
            return await super().on_task(request)

    wf = Workflow(name="wf", steps=[
        _step("prepare", ["a"], nxt=["apply"], compensation=["a"]),
        _step("apply", ["slow"], layer=1),
    ])
    cp = Hang()
    executor = WorkflowExecutor(wf, cp, StubWorkflowEngineClient())
    run = asyncio.create_task(executor.run())
    await asyncio.wait_for(started.wait(), 2)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert _compensated(cp) == []


# ------------------------------------------------------------------------- definition format


def test_psop_fields_parse_and_validate():
    wf = Workflow.from_dict({"steps": [
        {"name": "prepare", "subtasks": [{"agent": "a"}], "next": [{"step": "apply"}],
         "compensation": [{"agent": "a", "description": "restore", "input": {"data": {"k": 1}}}]},
        {"name": "apply", "layer": 1, "subtasks": [{"agent": "b"}],
         "approval": {"reason": "live change", "timeout_seconds": 900}},
        {"name": "flag", "layer": 0, "subtasks": [{"agent": "c"}], "approval": True},
    ]})
    prepare, apply, flag = wf.steps
    assert prepare.approval is None
    assert prepare.compensation[0].description == "restore"
    assert prepare.compensation[0].input.data == {"k": 1}
    assert apply.approval == ApprovalPolicy(reason="live change", timeout_seconds=900.0)
    assert flag.approval == ApprovalPolicy()
    assert find_workflow_errors(wf) == []


@pytest.mark.parametrize("approval", [
    "yes", {"reason": 3}, {"timeout_seconds": 0}, {"timeout_seconds": True},
    {"timeout_seconds": "60"}, {"approver": "me"},
])
def test_invalid_approval_definitions_are_rejected(approval):
    with pytest.raises(ValueError):
        Workflow.from_dict({"steps": [{"name": "s", "subtasks": [{"agent": "a"}], "approval": approval}]})


def test_approval_false_or_absent_means_no_gate():
    wf = Workflow.from_dict({"steps": [{"name": "s", "subtasks": [{"agent": "a"}], "approval": False}]})
    assert wf.steps[0].approval is None


def test_validator_reports_bad_compensation_and_approval_objects():
    wf = Workflow(steps=[WorkflowStep(
        name="s", subtasks=[Task(agent="a")],
        compensation=[Task(agent=" "), None], approval={"reason": "dict, not a policy"},
    )])
    errors = find_workflow_errors(wf)
    assert "step 's' has a compensation task with blank agent" in errors
    assert "step 's' has a null compensation task" in errors
    assert "step 's' approval must be an ApprovalPolicy" in errors


def test_decision_and_request_contracts():
    with pytest.raises(ValueError):
        ApprovalDecision.approve(" ")
    with pytest.raises(TypeError):
        ApprovalDecision("yes", "ops")
    assert ApprovalDecision.reject(" ops ").approver == "ops"
    with pytest.raises(ValueError):
        ApprovalRequest(execution_id="e", step_name=" ", reason="", tasks=())
    request = ApprovalRequest(execution_id="e", step_name="s", reason=None, tasks=None)
    assert request.reason == "" and request.tasks == ()


@pytest.mark.asyncio
async def test_cancelling_while_waiting_for_approval_sends_nothing():
    asked = asyncio.Event()

    class Waiting(_CP):
        async def on_approval(self, request):
            asked.set()
            await asyncio.sleep(5)

    wf = Workflow(name="wf", steps=[_step("apply", ["b"], approval=ApprovalPolicy())])
    client = StubWorkflowEngineClient()
    executor = WorkflowExecutor(wf, Waiting(), client)
    run = asyncio.create_task(executor.run())
    await asyncio.wait_for(asked.wait(), 2)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert client.sent == [] and executor.approval_records == []


@pytest.mark.asyncio
async def test_cancelling_during_compensation_stops_it():
    undoing = asyncio.Event()

    class SlowUndo(_CP):
        async def on_task(self, request):
            if request.phase == TaskPhase.COMPENSATE:
                undoing.set()
                await asyncio.sleep(5)
            return await super().on_task(request)

    cp = SlowUndo(failing={"c"})
    executor = WorkflowExecutor(_chain(), cp, StubWorkflowEngineClient())
    run = asyncio.create_task(executor.run())
    await asyncio.wait_for(undoing.wait(), 2)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert executor.compensation_records == []
