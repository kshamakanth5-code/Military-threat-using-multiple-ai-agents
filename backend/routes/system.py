from fastapi import APIRouter


def create_router(handlers):
    router = APIRouter(prefix='/api')
    router.add_api_route('/health', handlers['health'], methods=['GET'])
    router.add_api_route('/dataset', handlers['dataset'], methods=['GET'])
    router.add_api_route('/agents', handlers['agents'], methods=['GET'])
    router.add_api_route('/research-mode', handlers['research_mode'], methods=['GET'])
    router.add_api_route('/train', handlers['train'], methods=['POST'])
    router.add_api_route('/predict', handlers['predict'], methods=['POST'])
    return router
