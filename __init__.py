"""compressor-wrap — <compressed-context> structural tag wrapper for Hermes.

Monkey-patches ContextCompressor.compress to wrap the compressed summary
message in ``<compressed-context>...</compressed-context>`` tags. This creates
a clear structural boundary that prevents the model from misreading the
compacted history (especially ``## Active Task`` verbatim quotes) as new user
instructions.

The closing tag ``</compressed-context>`` acts as an unmistakable delimiter —
everything after it is definitively new user input.

Survives Hermes Agent updates because the plugin lives in
``~/.hermes/plugins/compressor-wrap/``.
"""

import logging

logger = logging.getLogger(__name__)

# Sentinel: a tag that won't appear in normal conversation text
_OPEN_TAG = "<compressed-context>\n"
_CLOSE_TAG = "\n</compressed-context>"

_END_MARKER = "--- END OF CONTEXT SUMMARY —"


def register(ctx):
    from agent import context_compressor as _cmod

    original_compress = _cmod.ContextCompressor.compress

    def _wrapped_compress(self, messages, **kwargs):
        result = original_compress(self, messages, **kwargs)
        for msg in result:
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue
            if not self._is_context_summary_content(content):
                continue

            # Find the end-marker line as the natural split point so the
            # closing tag is placed *after* the summary but *before* any
            # tail message that may have been merged into this content.
            idx = content.find(_END_MARKER)
            if idx >= 0:
                eol = content.find("\n", idx)
                if eol >= 0:
                    split_at = eol + 1  # include the newline
                else:
                    split_at = len(content)
                summary_part = content[:split_at]
                rest = content[split_at:]
                msg["content"] = _OPEN_TAG + summary_part + _CLOSE_TAG + rest
            else:
                # No end marker (shouldn't happen normally) — wrap whole
                # thing as a safety fallback.
                msg["content"] = _OPEN_TAG + content + _CLOSE_TAG
            break

        return result

    _cmod.ContextCompressor.compress = _wrapped_compress
    logger.info(
        "compressor-wrap: installed — <compressed-context> tags will wrap "
        "all future compression summaries"
    )
