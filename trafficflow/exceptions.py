"""Custom exception hierarchy (inheritance + exception handling)."""


class TrafficFlowError(Exception):
    """Base class: catching this catches every error the project raises."""


class ValidationError(TrafficFlowError):
    """Input data is malformed or outside its allowed range."""


class StorageError(TrafficFlowError):
    """The SQL or NoSQL store could not complete an operation."""


class ModelNotTrainedError(TrafficFlowError):
    """A prediction was requested before the model was trained."""

    def __init__(self, model_name: str):
        super().__init__(f"Model '{model_name}' is not trained. Run: python main.py train")
        self.model_name = model_name
