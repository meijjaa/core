"""LLM tools for the config integration."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
import heapq
import os
import shutil
import uuid
from typing import Any, override

import probatio

from homeassistant import config_entries
from homeassistant.components.llm import LLMTools
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.config import AUTOMATION_CONFIG_PATH
from homeassistant.const import CONF_ID
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import translation
from homeassistant.helpers.llm import (
    LLM_API_HOME_ASSISTANT,
    LLMContext,
    Tool,
    ToolAnnotations,
    ToolInput,
    ToolResult,
)
from homeassistant.loader import async_get_integration_descriptions
from homeassistant.util import dt as dt_util
from homeassistant.util.json import JsonObjectType, JsonValueType

from .automation import DATA_AUTOMATION_VIEW
from .const import DOMAIN

_SEARCH_LIMIT = 15
_INTEGRATION_FILTER_TYPES = ["integration", "helper"]
_STATUS_VALUES = ["loaded", "error", "not_loaded"]
_STATUS_STATES: dict[str, set[ConfigEntryState]] = {
    "loaded": {ConfigEntryState.LOADED},
    "error": {
        ConfigEntryState.SETUP_ERROR,
        ConfigEntryState.SETUP_RETRY,
        ConfigEntryState.MIGRATION_ERROR,
        ConfigEntryState.FAILED_UNLOAD,
    },
    "not_loaded": {
        ConfigEntryState.NOT_LOADED,
        ConfigEntryState.SETUP_IN_PROGRESS,
        ConfigEntryState.UNLOAD_IN_PROGRESS,
    },
}
_NON_EMPTY_STRING = probatio.All(str, probatio.Strip, probatio.NonEmpty())
_MIN_SHORT_ID_LEN = 4


def _resolve_language(hass: HomeAssistant, language: str | None) -> str:
    """Resolve a translation language code from an LLMContext language."""
    return language if language and language != "*" else (hass.config.language or "en")


def _format_short_entry_ids(entries: Iterable[ConfigEntry]) -> dict[str, str]:
    """Return a mapping of full entry_id to short '<domain>:<suffix>' ID.

    Short IDs reduce token usage and LLM transcription errors across tool calls.
    The trailing suffix starts at 4 characters and expands if another entry in the
    same domain shares that suffix.
    """
    groups: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for entry in entries:
        groups[(entry.domain, entry.entry_id[-_MIN_SHORT_ID_LEN:])].append(
            entry.entry_id
        )

    result: dict[str, str] = {}
    for (domain, _), group in groups.items():
        length = _MIN_SHORT_ID_LEN
        while len(group) > 1 and len({eid[-length:] for eid in group}) < len(group):
            length += 1
        for eid in group:
            result[eid] = f"{domain}:{eid[-length:]}"
    return result


def _resolve_short_entry_id(hass: HomeAssistant, entry_id: str) -> ConfigEntry:
    """Resolve a ConfigEntry from a '<domain>:<suffix>' short ID."""
    domain, sep, suffix = entry_id.partition(":")
    if not sep or not domain or len(suffix) < _MIN_SHORT_ID_LEN:
        raise HomeAssistantError(f"Config entry '{entry_id}' not found.")

    matches = [
        candidate
        for candidate in hass.config_entries.async_entries(domain.lower())
        if candidate.entry_id.endswith(suffix)
    ]
    if len(matches) != 1:
        raise HomeAssistantError(f"Config entry '{entry_id}' not found.")

    return matches[0]


def _resolve_entry_reason(entry: ConfigEntry) -> str | None:
    """Resolve a human-readable error reason for a ConfigEntry."""
    if key := entry.error_reason_translation_key:
        message = translation.async_get_exception_message(
            entry.error_reason_translation_domain or entry.domain,
            key,
            entry.error_reason_translation_placeholders,
        )
        if message != key:
            return message
        return entry.reason or key
    return entry.reason


def _error_result(error: str) -> ToolResult:
    """Return an error ToolResult."""
    return ToolResult(data={"error": error}, error=True)


def _format_config_entry(entry: ConfigEntry, short_id: str) -> JsonObjectType:
    """Format a ConfigEntry into a compact dictionary for LLM consumption."""
    result: JsonObjectType = {
        "entry_id": short_id,
        "domain": entry.domain,
        "title": entry.title,
        "state": entry.state.value,
    }
    if entry.disabled_by is not None:
        result["disabled_by"] = entry.disabled_by.value
    if entry.source == config_entries.SOURCE_IGNORE:
        result["source"] = entry.source
    if (reason := _resolve_entry_reason(entry)) is not None:
        result["reason"] = reason
    return result


def _iter_searchable_matches(
    query: str,
    descriptions: dict[str, Any],
    title_trans: dict[str, str],
    filter_type: str | None,
) -> Iterator[tuple[int, str, str, str]]:
    """Yield (rank, sort_name, domain, name) for config-flow integrations matching query.

    Lower rank numbers sort first with heapq.nsmallest:
    - 0: exact match on domain or name
    - 1: exact match on brand name
    - 2: substring match on domain or name
    - 3: substring match on brand name
    """
    sources: list[tuple[str, dict[str, Any], str]] = []
    if filter_type in (None, "integration"):
        for key, info in (
            descriptions["core"]["integration"] | descriptions["custom"]["integration"]
        ).items():
            if "integration_type" in info:
                sources.append((key, info, ""))
            elif sub := info.get("integrations"):
                brand = info.get("name", key).casefold()
                sources.extend((dom, meta, brand) for dom, meta in sub.items())
    if filter_type in (None, "helper"):
        sources.extend(
            (dom, meta, "")
            for dom, meta in (
                descriptions["core"]["helper"] | descriptions["custom"]["helper"]
            ).items()
        )

    for domain, meta, brand in sources:
        # Exclude YAML-only, hardware, virtual, and IoT-standard-only entries for now.
        if not meta.get("config_flow"):
            continue
        name = (
            meta.get("name") or title_trans.get(f"component.{domain}.title") or domain
        )
        dom_f, name_f = domain.casefold(), name.casefold()
        if query in (dom_f, name_f):
            rank = 0
        elif query == brand:
            rank = 1
        elif query in dom_f or query in name_f:
            rank = 2
        elif brand and query in brand:
            rank = 3
        else:
            continue
        yield (rank, name_f, domain, name)


class GetConfigEntriesTool(Tool):
    """LLM Tool to list and filter config entries."""

    name = "config__get_config_entries"
    title = "Get config entries"
    description = (
        "Retrieve installed Home Assistant config entries (configured integrations "
        "and helpers). Use this to inspect which integrations are set up, check their "
        "status ('loaded', 'error', 'not_loaded'), and see translated error reasons."
    )
    annotations = ToolAnnotations(
        read_only=True, destructive=False, idempotent=True, open_world=False
    )
    integration = DOMAIN
    parameters = probatio.Schema(
        {
            probatio.Optional(
                "domain",
                description=(
                    "Filter by integration domain (e.g. 'hue', 'zwave_js'). "
                    "Accepts a single domain or a list of domains."
                ),
            ): probatio.Any(
                _NON_EMPTY_STRING,
                probatio.All([_NON_EMPTY_STRING], probatio.Length(min=1)),
            ),
            probatio.Optional(
                "status",
                description=(
                    "Filter by status: 'loaded' (working normally), 'error' "
                    "(failed setup, retrying, migration error, or failed unload), "
                    "or 'not_loaded' (including disabled or ignored entries)."
                ),
            ): probatio.All(str, probatio.Lower, probatio.In(_STATUS_VALUES)),
        }
    )

    @override
    async def async_call(
        self, hass: HomeAssistant, tool_input: ToolInput, llm_context: LLMContext
    ) -> ToolResult:
        """Return matching config entries."""
        args = self.parameters(tool_input.tool_args)
        domain_filter: str | list[str] | None = args.get("domain")
        status_filter: str | None = args.get("status")

        entries = hass.config_entries.async_entries(
            include_ignore=True, include_disabled=True
        )

        if domain_filter is not None:
            domains = {
                d.lower()
                for d in (
                    (domain_filter,)
                    if isinstance(domain_filter, str)
                    else domain_filter
                )
            }
            entries = [entry for entry in entries if entry.domain.lower() in domains]

        short_ids = _format_short_entry_ids(entries)

        if status_filter is not None:
            allowed_states = _STATUS_STATES[status_filter]
            entries = [entry for entry in entries if entry.state in allowed_states]

        return ToolResult(
            data={
                "result": list[JsonValueType](
                    _format_config_entry(entry, short_ids[entry.entry_id])
                    for entry in entries
                )
            }
        )


class ReloadConfigEntryTool(Tool):
    """LLM Tool to reload a config entry."""

    name = "config__reload_config_entry"
    title = "Reload config entry"
    description = (
        "Reload an installed Home Assistant config entry by entry_id. Use this to "
        "recover an integration from a transient setup or connection error or apply "
        "changes."
    )
    annotations = ToolAnnotations(
        read_only=False, destructive=False, idempotent=True, open_world=False
    )
    integration = DOMAIN
    parameters = probatio.Schema(
        {
            probatio.Required(
                "entry_id",
                description=(
                    "The entry_id of the config entry to reload (e.g. 'hue:8K2M')."
                ),
            ): _NON_EMPTY_STRING,
        }
    )

    @override
    async def async_call(
        self, hass: HomeAssistant, tool_input: ToolInput, llm_context: LLMContext
    ) -> ToolResult:
        """Reload the specified config entry."""
        args = self.parameters(tool_input.tool_args)
        entry_id: str = args["entry_id"]

        try:
            entry = _resolve_short_entry_id(hass, entry_id)
        except HomeAssistantError as err:
            return _error_result(str(err))

        if entry.disabled_by is not None:
            return _error_result(
                f"Config entry '{entry_id}' cannot be reloaded because it is disabled."
            )
        if entry.source == config_entries.SOURCE_IGNORE:
            return _error_result(
                f"Config entry '{entry_id}' cannot be reloaded because it is ignored."
            )

        try:
            await hass.config_entries.async_reload(entry.entry_id)
        except config_entries.OperationNotAllowed:
            return _error_result(
                f"Config entry '{entry_id}' cannot be reloaded in state "
                f"'{entry.state.value}'."
            )

        result: JsonObjectType = {
            "entry_id": entry_id,
            "state": entry.state.value,
        }
        if (reason := _resolve_entry_reason(entry)) is not None:
            result["reason"] = reason

        return ToolResult(data={"result": result})


class SearchIntegrationsTool(Tool):
    """LLM Tool to search available integrations and helpers."""

    name = "config__search_integrations"
    title = "Search available integrations"
    description = (
        "Search the catalog of available Home Assistant integrations and helpers "
        "that can be set up via a config flow (including uninstalled ones) by name, "
        "domain, or brand. Use config__get_config_entries instead to list "
        "integrations that are already installed."
    )
    annotations = ToolAnnotations(
        read_only=True, destructive=False, idempotent=True, open_world=False
    )
    integration = DOMAIN
    parameters = probatio.Schema(
        {
            probatio.Required(
                "query",
                description=(
                    "Search text to match against integration name, domain, or "
                    "brand (case-insensitive)."
                ),
            ): _NON_EMPTY_STRING,
            probatio.Optional(
                "type",
                description="Filter results by type: 'integration' or 'helper'.",
            ): probatio.All(
                str, probatio.Lower, probatio.In(_INTEGRATION_FILTER_TYPES)
            ),
        }
    )

    @override
    async def async_call(
        self, hass: HomeAssistant, tool_input: ToolInput, llm_context: LLMContext
    ) -> ToolResult:
        """Search available integrations and helpers."""
        args = self.parameters(tool_input.tool_args)
        query = args["query"].casefold()
        filter_type: str | None = args.get("type")

        descriptions = await async_get_integration_descriptions(hass)
        lang = _resolve_language(hass, llm_context.language)
        title_trans = await translation.async_get_translations(
            hass,
            lang,
            "title",
            set(descriptions["core"].get("translated_name", ())),
        )

        best = heapq.nsmallest(
            _SEARCH_LIMIT,
            _iter_searchable_matches(query, descriptions, title_trans, filter_type),
        )
        return ToolResult(
            data={
                "result": list[JsonValueType](
                    {"domain": domain, "name": name} for _, _, domain, name in best
                )
            }
        )


_AUTOMATION_ID_DESCRIPTION = (
    "The id of the automation: the 'id' attribute of the automation entity, as "
    "stored in automations.yaml. The entity_id of the automation is also accepted."
)


def _resolve_automation_id(hass: HomeAssistant, automation_id: str) -> str:
    """Resolve an automation id or automation entity_id to the stored config id."""
    if not automation_id.startswith("automation."):
        return automation_id
    if (state := hass.states.get(automation_id)) is None or not (
        config_id := state.attributes.get(CONF_ID)
    ):
        raise HomeAssistantError(
            f"Automation '{automation_id}' not found or not editable (it has no id)."
        )
    return str(config_id)


_BACKUP_DIR = "automation_backups"
_BACKUP_KEEP = 30


def _backup_automations_file(config_path: str, backup_dir: str) -> str | None:
    """Copy automations.yaml to a timestamped file and keep the newest copies."""
    if not os.path.isfile(config_path):
        return None
    os.makedirs(backup_dir, exist_ok=True)
    name = f"automations-{dt_util.now():%Y%m%d-%H%M%S-%f}.yaml"
    shutil.copy2(config_path, os.path.join(backup_dir, name))
    backups = sorted(
        f
        for f in os.listdir(backup_dir)
        if f.startswith("automations-") and f.endswith(".yaml")
    )
    for old in backups[:-_BACKUP_KEEP]:
        os.remove(os.path.join(backup_dir, old))
    return f"{_BACKUP_DIR}/{name}"


async def _async_backup_automations(hass: HomeAssistant) -> str | None:
    """Back up automations.yaml before it is changed."""
    return await hass.async_add_executor_job(
        _backup_automations_file,
        hass.config.path(AUTOMATION_CONFIG_PATH),
        hass.config.path(_BACKUP_DIR),
    )


class GetAutomationConfigTool(Tool):
    """LLM Tool to read the configuration of an automation."""

    name = "config__get_automation_config"
    title = "Get automation configuration"
    description = (
        "Get the stored configuration of an automation (alias, description, "
        "triggers, conditions, actions, mode). Only automations stored in "
        "automations.yaml, i.e. those that can be edited in the UI, can be read."
    )
    annotations = ToolAnnotations(
        read_only=True, destructive=False, idempotent=True, open_world=False
    )
    integration = DOMAIN
    parameters = probatio.Schema(
        {
            probatio.Required(
                "automation_id", description=_AUTOMATION_ID_DESCRIPTION
            ): _NON_EMPTY_STRING
        }
    )

    @override
    async def async_call(
        self, hass: HomeAssistant, tool_input: ToolInput, llm_context: LLMContext
    ) -> ToolResult:
        """Return the automation configuration."""
        automation_id = _resolve_automation_id(
            hass, self.parameters(tool_input.tool_args)["automation_id"]
        )
        view = hass.data[DATA_AUTOMATION_VIEW]
        if (config := await view.async_get_value(hass, automation_id)) is None:
            raise HomeAssistantError(f"Automation '{automation_id}' not found.")
        return ToolResult(data={"result": {"automation_id": automation_id, **config}})


class SetAutomationConfigTool(Tool):
    """LLM Tool to create or update an automation."""

    name = "config__set_automation_config"
    title = "Create or update automation"
    description = (
        "Create an automation, or update an existing one when automation_id is "
        "given. The configuration is validated first and nothing is stored when it "
        "is invalid. Keys left out of config keep their stored value, so send the "
        "full configuration from config__get_automation_config with the changes "
        "applied, without its id. The automation is reloaded after it is stored. "
        "Returns the automation_id "
        "and previous_config, the stored configuration from before the change "
        "(null for a new automation). A copy of "
        "automations.yaml from before the change is kept in automation_backups."
    )
    annotations = ToolAnnotations(
        read_only=False, destructive=True, idempotent=False, open_world=False
    )
    integration = DOMAIN
    parameters = probatio.Schema(
        {
            probatio.Optional(
                "automation_id",
                description=(
                    _AUTOMATION_ID_DESCRIPTION
                    + " Leave out to create a new automation."
                ),
            ): _NON_EMPTY_STRING,
            probatio.Required(
                "config",
                description=(
                    "The automation configuration as in automations.yaml, for "
                    "example alias, description, triggers, conditions, actions "
                    "and mode."
                ),
            ): dict,
        }
    )

    @override
    async def async_call(
        self, hass: HomeAssistant, tool_input: ToolInput, llm_context: LLMContext
    ) -> ToolResult:
        """Validate and store the automation."""
        args = self.parameters(tool_input.tool_args)
        view = hass.data[DATA_AUTOMATION_VIEW]
        if "automation_id" in args:
            automation_id = _resolve_automation_id(hass, args["automation_id"])
        else:
            automation_id = uuid.uuid4().hex
        config = dict(args["config"])
        if config.pop(CONF_ID, automation_id) != automation_id:
            raise HomeAssistantError(
                "The id in config does not match the automation; leave it out of "
                "config and use automation_id instead."
            )
        try:
            await view.async_validate(hass, automation_id, config)
        except (probatio.Invalid, HomeAssistantError) as err:
            raise HomeAssistantError(
                f"Invalid automation configuration: {err}"
            ) from err
        backup_file = await _async_backup_automations(hass)
        previous = await view.async_write_value(hass, automation_id, config)
        return ToolResult(
            data={
                "result": {
                    "automation_id": automation_id,
                    "previous_config": previous,
                    "backup_file": backup_file,
                }
            }
        )


class DeleteAutomationTool(Tool):
    """LLM Tool to delete an automation."""

    name = "config__delete_automation"
    title = "Delete automation"
    description = (
        "Delete the automation with the given id from the configuration. Returns "
        "deleted_config, which config__set_automation_config can store again to "
        "restore the automation."
    )
    annotations = ToolAnnotations(
        read_only=False, destructive=True, idempotent=True, open_world=False
    )
    integration = DOMAIN
    parameters = probatio.Schema(
        {
            probatio.Required(
                "automation_id", description=_AUTOMATION_ID_DESCRIPTION
            ): _NON_EMPTY_STRING
        }
    )

    @override
    async def async_call(
        self, hass: HomeAssistant, tool_input: ToolInput, llm_context: LLMContext
    ) -> ToolResult:
        """Delete the automation."""
        automation_id = _resolve_automation_id(
            hass, self.parameters(tool_input.tool_args)["automation_id"]
        )
        view = hass.data[DATA_AUTOMATION_VIEW]
        if await view.async_get_value(hass, automation_id) is None:
            raise HomeAssistantError(f"Automation '{automation_id}' not found.")
        backup_file = await _async_backup_automations(hass)
        if (deleted := await view.async_delete_value(hass, automation_id)) is None:
            raise HomeAssistantError(f"Automation '{automation_id}' not found.")
        return ToolResult(
            data={
                "result": {
                    "automation_id": automation_id,
                    "deleted_config": deleted,
                    "backup_file": backup_file,
                }
            }
        )


@callback
def async_get_tools(
    hass: HomeAssistant, llm_context: LLMContext, api_id: str
) -> LLMTools | None:
    """Return the config LLM tools for the Home Assistant API."""
    if api_id != LLM_API_HOME_ASSISTANT:
        return None

    return LLMTools(
        tools=[
            GetConfigEntriesTool(),
            ReloadConfigEntryTool(),
            SearchIntegrationsTool(),
            GetAutomationConfigTool(),
            SetAutomationConfigTool(),
            DeleteAutomationTool(),
        ]
    )
