from types import SimpleNamespace

import pytest

from openrlhf.datasets.sft_dataset import SFTDataset


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0])
        self.map_calls = 0

    def map(self, *args, **kwargs):
        self.map_calls += 1
        raise AssertionError("pretokenized multiturn data must not be mapped again")

    def filter(self, predicate):
        return FakeDataset([row for row in self.rows if predicate(row)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.rows[key]
        return [row[key] for row in self.rows]


class FakeStrategy:
    def __init__(self):
        self.args = SimpleNamespace(
            data=SimpleNamespace(
                input_key="input",
                output_key=None,
                apply_chat_template=False,
            )
        )
        self.messages = []

    def print(self, message):
        self.messages.append(message)


def test_pretokenized_multiturn_skips_map_and_filters_invalid_rows():
    dataset = FakeDataset(
        [
            {
                "prompt": "prompt",
                "response": "response",
                "prompt_ids_len": 3,
                "response_ranges": [[3, 4]],
                "input_ids": [1, 2, 3],
            },
            {
                "prompt": None,
                "response": "discarded",
                "prompt_ids_len": 0,
                "response_ranges": [],
                "input_ids": [],
            },
        ]
    )
    strategy = FakeStrategy()

    result = SFTDataset(
        dataset=dataset,
        tokenizer=lambda *_args, **_kwargs: None,
        max_length=128,
        strategy=strategy,
        multiturn=True,
    )

    assert dataset.map_calls == 0
    assert result.prompts == ["prompt"]
    assert result.responses == ["response"]
    assert result.response_ranges == [[[3, 4]]]
    assert strategy.messages == [
        "Using preprocessed multiturn SFT fields; skipping dataset.map tokenization"
    ]


def test_aligned_pretokenized_data_is_returned_without_template_or_tokenization():
    dataset = FakeDataset(
        [{
            "input_ids": [10, 11, 12],
            "loss_mask": [0, 1, 1],
            "preprocess_schema_version": "leaf-pretokenized-template-v2",
        }]
    )
    strategy = FakeStrategy()
    result = SFTDataset(dataset, lambda *_args, **_kwargs: None, 81920, strategy)

    input_ids, attention_mask, loss_mask = result[0]
    assert input_ids.tolist() == [[10, 11, 12]]
    assert attention_mask.tolist() == [[1, 1, 1]]
    assert loss_mask.tolist() == [[0.0, 1.0, 1.0]]
    assert dataset.map_calls == 0
    assert strategy.messages == ["Using aligned pretokenized SFT input_ids/loss_mask"]


@pytest.mark.parametrize(
    "schema",
    ["leaf-pretokenized-qwen3-thinking-trl-v1", "mimo-pretokenized-qwen35-thinking-v1"],
)
def test_thinking_aligned_schema_is_supported_without_rerendering(schema):
    dataset = FakeDataset(
        [{
            "input_ids": [20, 21, 22],
            "loss_mask": [0, 1, 0],
            "preprocess_schema_version": schema,
        }]
    )
    result = SFTDataset(dataset, lambda *_args, **_kwargs: None, 81920, FakeStrategy())
    assert [tensor.tolist() for tensor in result[0]] == [[[20, 21, 22]], [[1, 1, 1]], [[0.0, 1.0, 0.0]]]
    assert dataset.map_calls == 0


def test_aligned_pretokenized_data_fails_closed_on_invalid_mask():
    dataset = FakeDataset(
        [{
            "input_ids": [10, 11],
            "loss_mask": [0, 2],
            "preprocess_schema_version": "leaf-pretokenized-template-v2",
        }]
    )
    with pytest.raises(ValueError, match="non-binary loss_mask"):
        SFTDataset(dataset, lambda *_args, **_kwargs: None, 81920, FakeStrategy())
