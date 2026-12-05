"""Phase D, generate: answer from context, usage caps, and failure copy.

Front door for the generate stage. Code outside this folder imports only from here.
"""

from answer.generate.errors import anthropic_user_reason, hosted_user_reason
from answer.generate.generate_step import (
    active_provider_for_errors,
    answer_from_context,
    generation_failure_reason,
)
from answer.generate.usage_caps import (
    DEFAULT_DAILY_CAP,
    DEFAULT_UPLOAD_MAX_MB,
    DEFAULT_VISITOR_HOURLY_CAP,
    ModelCallPermit,
    UsageStore,
    begin_model_call,
    daily_cap,
    reset_usage_store,
    upload_controls_open,
    upload_exceeds_cap,
    upload_limit_label,
    upload_max_bytes,
    upload_max_mb,
    usage_store,
    visitor_address,
    visitor_hourly_cap,
    visitor_key,
    visitor_uploads_enabled,
)

__all__ = [
    "DEFAULT_DAILY_CAP",
    "DEFAULT_UPLOAD_MAX_MB",
    "DEFAULT_VISITOR_HOURLY_CAP",
    "ModelCallPermit",
    "UsageStore",
    "active_provider_for_errors",
    "answer_from_context",
    "anthropic_user_reason",
    "begin_model_call",
    "daily_cap",
    "generation_failure_reason",
    "hosted_user_reason",
    "reset_usage_store",
    "upload_controls_open",
    "upload_exceeds_cap",
    "upload_limit_label",
    "upload_max_bytes",
    "upload_max_mb",
    "usage_store",
    "visitor_address",
    "visitor_hourly_cap",
    "visitor_key",
    "visitor_uploads_enabled",
]
