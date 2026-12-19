# postbox

    from postbox import MemoryTransport, Msg, send

    send(Msg("ada", "hello"), MemoryTransport())

Use an `Outbox` to collect messages. `Outbox.flush` calls `send` for each `Msg`.
