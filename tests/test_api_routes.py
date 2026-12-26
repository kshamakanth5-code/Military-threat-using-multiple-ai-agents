import unittest

from backend.server import app


class ApiRouteRegistrationTests(unittest.TestCase):
    def test_existing_api_routes_remain_registered(self):
        openapi_routes = {
            (path, method.upper())
            for path, operations in app.openapi()['paths'].items()
            for method in operations
        }
        expected = {
            ('/api/health', 'GET'),
            ('/api/register', 'POST'),
            ('/api/login', 'POST'),
            ('/api/forgot-password', 'POST'),
            ('/api/reset-password', 'POST'),
            ('/api/resend-confirmation', 'POST'),
            ('/api/analyze-frame', 'POST'),
            ('/api/threat-alert', 'POST'),
            ('/api/test-threat-email', 'POST'),
            ('/api/agents', 'GET'),
            ('/api/agent-feedback', 'POST'),
            ('/api/dataset', 'GET'),
            ('/api/multimodal-risk', 'POST'),
            ('/api/temporal-context', 'POST'),
            ('/api/anomaly-risk', 'POST'),
            ('/api/research-mode', 'GET'),
            ('/api/train', 'POST'),
            ('/api/predict', 'POST'),
        }
        self.assertTrue(expected.issubset(openapi_routes))


if __name__ == '__main__':
    unittest.main()
