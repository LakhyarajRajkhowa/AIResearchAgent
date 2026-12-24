
"""Pydantic models for research plans and their subtasks."""

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class ResearchSubtaskStatus(str, Enum):
    """Lifecycle status of a research subtask."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchSubtask(BaseModel):
    """A single task within a research plan."""

    id: UUID = Field(default_factory=uuid4)
    title: str
    description: str
    status: ResearchSubtaskStatus = ResearchSubtaskStatus.PENDING
    dependencies: list[UUID] = Field(default_factory=list)

    @field_validator("title", "description")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject empty or whitespace-only text."""
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @model_validator(mode="after")
    def validate_dependencies(self):
        """Reject duplicate dependencies and self-dependencies."""

        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("Duplicate dependencies are not allowed.")

        if self.id in self.dependencies:
            raise ValueError("A subtask cannot depend on itself.")

        return self


class ResearchPlan(BaseModel):
    """A structured plan for investigating a research question."""

    id: UUID = Field(default_factory=uuid4)
    research_question: str
    title: str
    description: str
    subtasks: list[ResearchSubtask] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator("research_question", "title", "description")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject empty or whitespace-only text."""
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @model_validator(mode="after")
    def validate_subtask_relationships(self):
        """Validate subtask IDs, dependencies, and dependency cycles."""

        subtask_ids = [task.id for task in self.subtasks]

        if len(subtask_ids) != len(set(subtask_ids)):
            raise ValueError("Subtask IDs must be unique.")

        known_ids = set(subtask_ids)

        for task in self.subtasks:
            for dependency_id in task.dependencies:
                if dependency_id not in known_ids:
                    raise ValueError(
                        f"Subtask '{task.title}' references an "
                        f"unknown dependency: {dependency_id}"
                    )

        # Detect circular dependencies using depth-first search.
        graph = {
            task.id: task.dependencies
            for task in self.subtasks
        }

        visiting: set[UUID] = set()
        visited: set[UUID] = set()

        def has_cycle(task_id: UUID) -> bool:
            if task_id in visiting:
                return True

            if task_id in visited:
                return False

            visiting.add(task_id)

            for dependency_id in graph[task_id]:
                if has_cycle(dependency_id):
                    return True

            visiting.remove(task_id)
            visited.add(task_id)

            return False

        for task_id in subtask_ids:
            if has_cycle(task_id):
                raise ValueError(
                    "Circular dependencies detected between subtasks."
                )

        return self
