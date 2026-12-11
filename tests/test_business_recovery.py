"""Recovery worker unit test; no credentials or real cloud calls."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from ml_cloudrun_demo import business_recovery as recovery


class TestRecovery(TestCase):
    def test_worker_continues_after_failure(self):
        store = Mock()
        query = store.cases.where.return_value.order_by.return_value
        page = query.limit.return_value
        page.stream.return_value = [SimpleNamespace(id="a"), SimpleNamespace(id="b")]
        page.start_after.return_value.stream.return_value = []
        publisher = Mock()

        def publish_case(case_id, publish, timeout):
            if case_id == "a":
                raise TimeoutError("no ack")
            publish(b"event").result(timeout=timeout)
            return 1

        store.publish_case.side_effect = publish_case
        with patch.object(recovery.firestore, "FieldFilter", create=True):
            self.assertEqual(recovery.recover(store, publisher, "topic"), (1, 1))
        publisher.publish.assert_called_once_with("topic", b"event")
        self.assertEqual(store.publish_case.call_count, 2)


if __name__ == "__main__":
    main(verbosity=2)
