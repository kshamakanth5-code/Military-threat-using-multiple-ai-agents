from fastapi import APIRouter


def create_router(handlers):
    router = APIRouter(prefix='/api')
    router.add_api_route('/analyze-frame', handlers['analyze_frame'], methods=['POST'])
    router.add_api_route('/multimodal-risk', handlers['multimodal_risk'], methods=['POST'])
    router.add_api_route('/temporal-context', handlers['temporal_context'], methods=['POST'])
    router.add_api_route('/anomaly-risk', handlers['anomaly_risk'], methods=['POST'])
    router.add_api_route('/agent-feedback', handlers['agent_feedback'], methods=['POST'])
    return router
