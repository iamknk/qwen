import json
from jsonschema import Draft202012Validator

SCHEMA = {
    "type": "object",
    "properties": {
        "foundFilters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "options": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"key": {"type": "string"}},
                            "required": ["key"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["key", "options"],
                "additionalProperties": False,
            },
        },
        "foundSorting": {"type": ["string", "null"]},
        "minPrice": {"type": ["integer", "null"]},
        "maxPrice": {"type": ["integer", "null"]},
    },
    "required": ["foundFilters", "foundSorting", "minPrice", "maxPrice"],
    "additionalProperties": False,
}

VALIDATOR = Draft202012Validator(SCHEMA)

def validate_or_none(obj):
    errors = list(VALIDATOR.iter_errors(obj))
    return None if errors else obj
