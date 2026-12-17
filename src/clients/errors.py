class UpstreamError(Exception):
    """A safe error message for a failed external service call."""


class UpstreamTimeoutError(UpstreamError):
    pass


class UpstreamUnavailableError(UpstreamError):
    pass


class UpstreamBadResponseError(UpstreamError):
    pass
