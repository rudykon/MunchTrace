class TCNEventModelInterface:
    """Placeholder interface for future TCN event model integration."""

    def fit(self, *args, **kwargs):
        raise NotImplementedError("TCN integration is not implemented in baseline.")

    def predict_events(self, *args, **kwargs):
        raise NotImplementedError("TCN integration is not implemented in baseline.")
