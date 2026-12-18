"""Acceptance entry point. State and current turn use no RD features."""

from .unified import create_app as unified_app


def create_app():
    return unified_app(backup=True, current_turn=True)
