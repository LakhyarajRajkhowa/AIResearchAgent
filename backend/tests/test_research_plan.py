
"""Tests for research plan and subtask models."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.models.research_plan import (
    ResearchPlan,
    ResearchSubtask,
    ResearchSubtaskStatus,
)


def create_subtask(**overrides) -> ResearchSubtask:
    """Create a valid subtask with optional field overrides."""
    data = {
        "title": "Study embeddings",
        "description": "Understand vector representations.",
    }
    data.update(overrides)
    return ResearchSubtask(**data)


def create_plan(**overrides) -> ResearchPlan:
    """Create a valid research plan with optional field overrides."""
    data = {
        "research_question": "How do vector databases work?",
        "title": "Understanding Vector Databases",
        "description": "Study vector storage and similarity search.",
    }
    data.update(overrides)
    return ResearchPlan(**data)


# ResearchSubtask tests


def test_subtask_creation():
    task = create_subtask()

    assert task.title == "Study embeddings"
    assert task.status == ResearchSubtaskStatus.PENDING
    assert task.dependencies == []
    assert task.id is not None


def test_subtask_generates_unique_ids():
    task1 = create_subtask()
    task2 = create_subtask()

    assert task1.id != task2.id


def test_subtask_rejects_empty_title():
    with pytest.raises(ValidationError):
        create_subtask(title="   ")


def test_subtask_rejects_empty_description():
    with pytest.raises(ValidationError):
        create_subtask(description="")


def test_subtask_strips_whitespace():
    task = create_subtask(title="  Embeddings  ")

    assert task.title == "Embeddings"


def test_subtask_rejects_duplicate_dependencies():
    dependency_id = uuid4()

    with pytest.raises(ValidationError):
        create_subtask(
            dependencies=[dependency_id, dependency_id]
        )


def test_subtask_rejects_self_dependency():
    task_id = uuid4()

    with pytest.raises(ValidationError):
        create_subtask(
            id=task_id,
            dependencies=[task_id],
        )


def test_subtask_rejects_invalid_status():
    with pytest.raises(ValidationError):
        create_subtask(status="unknown")


# ResearchPlan tests


def test_research_plan_creation():
    plan = create_plan(
        subtasks=[create_subtask()]
    )

    assert plan.title == "Understanding Vector Databases"
    assert len(plan.subtasks) == 1
    assert plan.created_at is not None
    assert plan.created_at.tzinfo is not None


def test_research_plan_generates_unique_ids():
    plan1 = create_plan()
    plan2 = create_plan()

    assert plan1.id != plan2.id


@pytest.mark.parametrize(
    "field",
    ["research_question", "title", "description"],
)
def test_research_plan_rejects_empty_text(field):
    with pytest.raises(ValidationError):
        create_plan(**{field: "   "})


def test_research_plan_rejects_duplicate_subtask_ids():
    task_id = uuid4()

    task1 = create_subtask(id=task_id)
    task2 = create_subtask(id=task_id, title="Study search")

    with pytest.raises(ValidationError):
        create_plan(subtasks=[task1, task2])


def test_research_plan_rejects_unknown_dependency():
    task = create_subtask(dependencies=[uuid4()])

    with pytest.raises(ValidationError):
        create_plan(subtasks=[task])


def test_research_plan_accepts_valid_dependency():
    task1 = create_subtask()
    task2 = create_subtask(
        title="Study similarity search",
        dependencies=[task1.id],
    )

    plan = create_plan(subtasks=[task1, task2])

    assert len(plan.subtasks) == 2
    assert plan.subtasks[1].dependencies == [task1.id]


def test_research_plan_rejects_circular_dependencies():
    task1_id = uuid4()
    task2_id = uuid4()

    task1 = create_subtask(
        id=task1_id,
        dependencies=[task2_id],
    )
    task2 = create_subtask(
        id=task2_id,
        dependencies=[task1_id],
    )

    with pytest.raises(
        ValidationError,
        match="Circular dependencies",
    ):
        create_plan(subtasks=[task1, task2])


def test_research_plan_accepts_valid_dependency_chain():
    task1 = create_subtask()
    task2 = create_subtask(
        title="Study similarity search",
        dependencies=[task1.id],
    )
    task3 = create_subtask(
        title="Compare vector databases",
        dependencies=[task2.id],
    )

    plan = create_plan(subtasks=[task1, task2, task3])

    assert len(plan.subtasks) == 3


# Serialization tests


def test_research_plan_json_round_trip():
    task = create_subtask()
    plan = create_plan(subtasks=[task])

    json_data = plan.model_dump_json()

    restored_plan = ResearchPlan.model_validate_json(json_data)

    assert restored_plan.id == plan.id
    assert restored_plan.title == plan.title
    assert restored_plan.research_question == plan.research_question
    assert restored_plan.subtasks[0].id == task.id
    assert restored_plan.subtasks[0].title == task.title
    assert restored_plan.created_at == plan.created_at


def test_research_plan_generates_json_schema():
    schema = ResearchPlan.model_json_schema()

    assert schema["title"] == "ResearchPlan"
    assert "research_question" in schema["properties"]
    assert "subtasks" in schema["properties"]
