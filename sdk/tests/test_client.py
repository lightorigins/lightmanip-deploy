import json
import unittest
from unittest.mock import patch

from lightorigins import Client


class ClientTest(unittest.TestCase):
    def test_session(self):
        layout = dict(
            views=["left"],
            arm_order=["single"],
            pose_frame="tcp",
            layout_id="one",
            state_dim=10,
            action_dim=10,
            fps=30,
            chunk_size=1,
            image_lead=2,
        )
        with patch("lightorigins.manipulation.HTTPSConnection") as connection:
            http = connection.return_value
            response = http.getresponse.return_value
            response.status = 200
            response.getheader.return_value = "session"
            response.read.return_value = json.dumps({"layouts": [layout]}).encode()
            client = Client(api_key="example")
            with client.manipulation(views=["left"], arm_order=["single"]) as session:
                for step, lead in enumerate([0, 2]):
                    response.read.return_value = json.dumps(
                        dict(
                            step=step,
                            fps=30,
                            image_lead=lead,
                            pose_frame="tcp",
                            moving=[False],
                            relative_actions=[[0] * 10],
                            stop=False,
                        )
                    ).encode()
                    session.step("Wait", [b"jpeg"], [0] * 10)
                    method, path, body, headers = http.request.call_args.args
                    self.assertEqual((method, path), ("POST", "/v1/inference"))
                    self.assertEqual(headers["Authorization"], "Bearer example")
                    self.assertEqual(headers["X-Session-ID"], "session" if step else "NEW_SESSION")
                    self.assertEqual(json.loads(body)["images"], ["anBlZw=="])
                response.status = 204
            self.assertEqual(http.request.call_args.args[:2], ("DELETE", "/v1/manipulation/sessions/session"))
            http.close.assert_called_once()

    def test_invalid_address(self):
        with self.assertRaises(ValueError):
            Client(api_key="example", base_url="http://example.org").manipulation(views=["left"], arm_order=["single"])
