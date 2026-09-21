import os
import secrets
from web3 import Web3
from eth_account import Account

RPC_URL = os.getenv("POLYGON_AMOY_RPC_URL", "https://rpc-amoy.polygon.technology/")
PRIVATE_KEY = os.getenv("ANCHOR_PRIVATE_KEY", None)
CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS", None)

CONTRACT_ABI = [
    {
        "inputs": [{"internalType": "bytes16", "name": "id", "type": "bytes16"}, {"internalType": "bytes32", "name": "h", "type": "bytes32"}],
        "name": "anchor",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [{"internalType": "bytes16", "name": "", "type": "bytes16"}],
        "name": "anchors",
        "outputs": [{"internalType": "bytes32", "name": "", "type": "bytes32"}],
        "stateMutability": "view",
        "type": "function"
    }
]

class ChainClient:
    def __init__(self):
        self.w3 = None
        self.is_mock = False
        self.contract = None

        if not PRIVATE_KEY:
            print("Chain: No private key found. Running in MOCK mode.")
            self.is_mock = True
            return

        try:
            self.w3 = Web3(Web3.HTTPProvider(RPC_URL))
            if not self.w3.is_connected():
                raise ConnectionError("Cannot connect to RPC")

            self.account = Account.from_key(PRIVATE_KEY)

            if CONTRACT_ADDRESS:
                self.contract = self.w3.eth.contract(address=Web3.to_checksum_address(CONTRACT_ADDRESS), abi=CONTRACT_ABI)
            else:
                print("Chain: No CONTRACT_ADDRESS set. Deployment required first.")

        except Exception as e:
            print(f"Chain: Web3 connection failed ({e}). Falling back to MOCK mode.")
            self.is_mock = True

    def anchor_hash(self, session_id: str, sha256_hex: str) -> str:
        if self.is_mock:
            mock_tx = "0x" + secrets.token_hex(32)
            print(f"Chain [MOCK]: Anchored session {session_id} with hash {sha256_hex}. TX: {mock_tx}")
            return mock_tx

        try:
            if len(session_id) >= 32:
                id_bytes = bytes.fromhex(session_id[:32])[:16]
            else:
                id_bytes = session_id.encode('utf-8').ljust(16, b'\0')[:16]

            hash_bytes = bytes.fromhex(sha256_hex)

            nonce = self.w3.eth.get_transaction_count(self.account.address)
            txn = self.contract.functions.anchor(id_bytes, hash_bytes).build_transaction({
                'chainId': 80002,
                'gas': 100000,
                'maxFeePerGas': self.w3.to_wei('50', 'gwei'),
                'maxPriorityFeePerGas': self.w3.to_wei('2', 'gwei'),
                'nonce': nonce,
            })

            signed_txn = self.w3.eth.account.sign_transaction(txn, private_key=PRIVATE_KEY)
            tx_hash = self.w3.eth.send_raw_transaction(signed_txn.rawTransaction)

            print(f"Chain: Transaction sent. TX: {tx_hash.hex()}")
            return tx_hash.hex()

        except Exception as e:
            print(f"Chain: Error anchoring ({e}). Returning mock tx.")
            return "0x" + secrets.token_hex(32)

    def get_anchored_hash(self, session_id: str) -> str | None:
        if self.is_mock:
            return None

        try:
            if len(session_id) >= 32:
                id_bytes = bytes.fromhex(session_id[:32])[:16]
            else:
                id_bytes = session_id.encode('utf-8').ljust(16, b'\0')[:16]

            result = self.contract.functions.anchors(id_bytes).call()
            return result.hex() if result != b'\x00'*32 else None
        except Exception as e:
            print(f"Chain: Error reading anchor ({e}).")
            return None

chain_client = ChainClient()
