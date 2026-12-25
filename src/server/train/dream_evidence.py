"""Reachable durable states for one no-replace publication. No I/O here."""


def classify(private, conversation, stage, destination):
    if not stage and destination and (private, conversation) in {
        ('intent', 'intent'), ('committed', 'intent'),
        ('committed', 'committed'), ('committed', 'completed'),
    }:
        return 'commit'
    if not destination:
        if private == 'none' and conversation in ('reserved', 'retryable'):
            return 'abort'
        if stage and private in ('intent', 'aborted') and conversation in ('reserved', 'intent'):
            return 'abort'
        if private == 'aborted' and conversation == 'retryable':
            return 'abort'
    return 'blocked'
