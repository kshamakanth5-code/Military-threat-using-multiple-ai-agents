from fastapi import APIRouter


def create_router(handlers):
    router = APIRouter(prefix='/api')
    router.add_api_route('/threat-alert', handlers['threat_alert'], methods=['POST'])
    router.add_api_route('/test-threat-email', handlers['test_threat_email'], methods=['POST'])
    return router
