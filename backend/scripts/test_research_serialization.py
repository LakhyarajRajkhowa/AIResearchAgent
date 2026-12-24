
"""Test research plan serialization and deserialization."""

from app.models.research_plan import ResearchPlan


def main() -> None:
    # Create a research plan.
    plan = ResearchPlan(
        research_question="How do vector databases work?",
        title="Understanding Vector Databases",
        description="Study vector embeddings and similarity search.",
        subtasks=[
            {
                "title": "Study embeddings",
                "description": "Understand vector representations.",
            },
            {
                "title": "Study similarity search",
                "description": "Understand nearest-neighbor search.",
            },
        ],
    )

    # Serialize the Python object into a JSON string.
    json_data = plan.model_dump_json(indent=4)

    print("Serialized JSON:")
    print(json_data)

    # Reconstruct the Python object from JSON.
    restored_plan = ResearchPlan.model_validate_json(json_data)

    print("\nDeserialization verification:")
    print("Original ID:", plan.id)
    print("Restored ID:", restored_plan.id)
    print("Original title:", plan.title)
    print("Restored title:", restored_plan.title)

    assert plan.id == restored_plan.id
    assert plan.title == restored_plan.title
    assert len(plan.subtasks) == len(restored_plan.subtasks)

    print("\nSerialization and deserialization successful!")


if __name__ == "__main__":
    main()
