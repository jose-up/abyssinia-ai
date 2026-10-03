from dataclasses import field


class AnnotationPipeline:

    def __init__(self, num_entries):
        self.num_entries = num_entries
        self.entries = []
    @property
    def entries(self):
        return self._entries

    @entries.setter
    def entries(self, value):
        if len(value) > self.num_entries:
            raise ValueError(f"Cannot set entries to more than {self.num_entries}")
        self._entries = value

    def add_entry(self, entry):
        self.entries.append(entry)
        return self

    def remove_entry(self, entry):
        self.entries.remove(entry)
        return self

class ModelRiskConfig:
    categories: list[str] = field(default_factory=list)
    default_thresholds: dict = field(
        default_factory=lambda: {
            "data_collection": 0.5,
            "malicious_protection": 0.15,
            "user_ownership": 0.15,
            "financial_restriction": 0.1,
            "warranty_voiding": 0.1
        }
    )
