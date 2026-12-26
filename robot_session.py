# robot_session.py
from kortex_api.TCPTransport import TCPTransport
from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.autogen.messages import Session_pb2
import config

def create_session():
    transport = TCPTransport()
    transport.connect(config.ROBOT_IP, config.PORT_TCP)

    router = RouterClient(transport, lambda e: print(f"Router error: {e}"))
    session_manager = SessionManager(router)

    session_info = Session_pb2.CreateSessionInfo()
    session_info.username = config.USERNAME
    session_info.password = config.PASSWORD
    session_info.session_inactivity_timeout = 60000
    session_info.connection_inactivity_timeout = 2000

    session_manager.CreateSession(session_info)
    return transport, router, session_manager

def close_session(transport, session_manager):
    session_manager.CloseSession()
    transport.disconnect()