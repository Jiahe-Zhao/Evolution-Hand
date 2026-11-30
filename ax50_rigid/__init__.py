"""Checkout-relative AX50 rigid/tactile runtime."""
from portable_runtime import bootstrap
bootstrap()
from .runtime import HandRuntime
__all__=['HandRuntime']

__version__='1.0.0'
