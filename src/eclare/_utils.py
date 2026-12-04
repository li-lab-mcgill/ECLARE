"""Small helpers without heavy dependencies (importable by every module)."""


class PrintableLambda:
    """Callable wrapper with a readable repr (used for the optional decoder losses in the hyperparameter tables)."""

    def __init__(self, func, name="CustomLambda"):
        self.func = func
        self.name = name

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    def __repr__(self):
        return f"<PrintableLambda: {self.name}>"
