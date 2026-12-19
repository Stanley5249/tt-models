import unittest

from postbox import MemoryTransport, Msg, Outbox, send


class PostboxTest(unittest.TestCase):
    def test_send(self):
        transport = MemoryTransport()
        self.assertEqual(send(Msg("ada", "hello"), transport), 1)
        self.assertEqual(transport.sent, [("ada", "hello")])

    def test_needs_recipient(self):
        with self.assertRaises(ValueError):
            send(Msg("", "hello"), MemoryTransport())

    def test_outbox(self):
        outbox = Outbox(MemoryTransport())
        outbox.add("ada", "one")
        outbox.add("bob", "two")
        self.assertEqual(outbox.flush(), [1, 2])
        self.assertEqual(outbox.waiting, [])


if __name__ == "__main__":
    unittest.main()
