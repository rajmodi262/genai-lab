import sys

from langchain_core.tools import StructuredTool
from lfx.custom.custom_component.component import Component
from lfx.field_typing import Tool
from lfx.io import Output, StrInput


class OfflineLabTools(Component):
    display_name = "Lab 6 Offline Tools"
    description = "Calculator, date/time, unit converter, offline knowledge search and notes, as agent tools."
    icon = "wrench"
    name = "OfflineLabTools"

    inputs = [
        StrInput(name="project_dir", display_name="Project folder",
                 value=r"D:\GEN AI FINAL TERM LAB PRACTICAL",
                 info="Folder that contains app/common/tools.py and data/articles."),
    ]
    outputs = [Output(display_name="Tools", name="tools", method="build_tools", types=["Tool"])]

    def build_tools(self) -> list[Tool]:
        app_dir = self.project_dir.rstrip("\/") + r"\app"
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        from common import tools as T

        out = []
        for name, (fn, schema) in T.TOOLS.items():
            out.append(StructuredTool.from_function(func=fn, name=name, description=schema["function"]["description"]))
        self.status = f"{len(out)} tools: " + ", ".join(T.TOOLS)
        return out
