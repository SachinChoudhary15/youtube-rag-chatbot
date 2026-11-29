



from tests.evaluation.dataset import EVALUATION_DATASET


def test_evaluation_dataset_is_not_empty():
    assert len(EVALUATION_DATASET) > 0


def test_every_sample_has_required_fields():
    required_fields = {
        "id",
        "question",
        "expected_answer",
        "expected_keywords",
        "category",
    }

    for sample in EVALUATION_DATASET:
        assert required_fields.issubset(sample.keys())


def test_evaluation_sample_ids_are_unique():
    sample_ids = [sample["id"] for sample in EVALUATION_DATASET]

    assert len(sample_ids) == len(set(sample_ids))


def test_questions_and_answers_are_not_empty():
    for sample in EVALUATION_DATASET:
        assert isinstance(sample["question"], str)
        assert sample["question"].strip()

        assert isinstance(sample["expected_answer"], str)
        assert sample["expected_answer"].strip()


def test_expected_keywords_are_valid():
    for sample in EVALUATION_DATASET:
        assert isinstance(sample["expected_keywords"], list)
        assert len(sample["expected_keywords"]) > 0

        for keyword in sample["expected_keywords"]:
            assert isinstance(keyword, str)
            assert keyword.strip()


def test_categories_are_valid():
    allowed_categories = {
        "conceptual",
        "reasoning",
        "technical",
    }

    for sample in EVALUATION_DATASET:
        assert sample["category"] in allowed_categories
