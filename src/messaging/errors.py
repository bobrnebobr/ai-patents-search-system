class QueueFullError(RuntimeError):
    pass


class PublishUncertainError(QueueFullError):
    pass
