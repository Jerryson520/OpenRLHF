from types import SimpleNamespace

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

    def __getitem__(self, key):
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
            },
            {
                "prompt": None,
                "response": "discarded",
                "prompt_ids_len": 0,
                "response_ranges": [],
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

