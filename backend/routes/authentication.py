from fastapi import APIRouter


def create_router(handlers):
    router = APIRouter(prefix='/api')
    router.add_api_route('/register', handlers['register'], methods=['POST'])
    router.add_api_route('/login', handlers['login'], methods=['POST'])
    router.add_api_route('/forgot-password', handlers['forgot_password'], methods=['POST'])
    router.add_api_route('/reset-password', handlers['reset_password'], methods=['POST'])
    router.add_api_route('/resend-confirmation', handlers['resend_confirmation'], methods=['POST'])
    return router
