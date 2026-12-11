

from dataclasses import dataclass

import db


@dataclass
class Context:
    db_path: str = str(db.DEFAULT_PATH)   # which database the tools read (evals can swap it)
    role: str = "customer"
    customer_id: str | None = None        # who is signed in (None = anonymous); used by auth cases
