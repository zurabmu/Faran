from docs.extensions.backends.reader import BackendClass
from docs.extensions.html import NewElement


class BackendsGenerator:
    def backends(self) -> NewElement:
        return NewElement("faran-backends")

    def panel(self, backend_class: BackendClass) -> NewElement:
        return NewElement(
            "div", slot=backend_class.backend, children=[backend_class.documentation]
        )
