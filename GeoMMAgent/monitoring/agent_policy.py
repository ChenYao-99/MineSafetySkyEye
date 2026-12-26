"""GeoMMAgent decisions over locally verified, text-only monitoring evidence."""

import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

import httpx
from camel.agents import ChatAgent
from camel.models.openai_compatible_model import OpenAICompatibleModel
from camel.utils.token_counting import BaseTokenCounter
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs.loader import DEFAULT_MODEL, load_config
from coordinator import AgentCoordinator

PROVIDER = 'dashscope.aliyuncs.com'

TASKS = {
    'pair': ('ObservationPlanningAgent',
             '从已通过日期和格网校验的备选中，选择共同有效观测比例最高的一项。'),
    'revisit': ('DetectionReviewAgent',
                '在已可比的区域中选一个做局部检测。优先选新增疑似像元最多的一项。'
                '如果没有新增疑似像元，选skip。'),
    'active_revisit': ('ActiveDetectionAgent',
                       '从允许的选项中选择一个区域进行局部复测。change_outside_mask 表示初筛掩膜外的观测变化。'
                       '优先考虑有明确观测变化且可能被初筛漏掉的区域，同时比较覆盖和变化证据。'
                       'model_candidate 表示已有分割候选。证据不足时选择 skip。'),
}
ROI_COUNTS = ('area_px', 'added_candidate_pixels')


class ByteCounter(BaseTokenCounter):
    """Conservative local accounting for short text prompts."""

    def count_tokens_from_messages(self, messages):
        return len(json.dumps(messages, ensure_ascii=False, default=str).encode('utf-8'))

    def encode(self, text):
        return list(text.encode('utf-8'))

    def decode(self, token_ids):
        return bytes(token_ids).decode('utf-8', errors='ignore')


def project_evidence(stage, options):
    """Copy only approved numeric evidence and generated candidate aliases."""
    if stage not in TASKS or not options or len(options) > 12:
        raise ValueError('Invalid decision stage or evidence count')
    result = []
    for option in options:
        ident = option['id']
        if stage == 'pair':
            ratio = option['common_valid_ratio']
            if not re.fullmatch(r'backup_t2_[1-9][0-9]*', ident) or not 0.6 <= ratio <= 1:
                raise ValueError('Invalid observation option')
            result.append({'id': ident, 'common_valid_ratio': float(ratio)})
        else:
            if not re.fullmatch(r'roi_[1-3]', ident):
                raise ValueError('Invalid revisit alias')
            counts = {key: option[key] for key in ROI_COUNTS}
            if any(type(value) is not int or value < 0 for value in counts.values()):
                raise ValueError('Invalid count in revisit evidence')
            if stage == 'active_revisit':
                source = option['source']
                changed = option['change_pixels']
                valid = option['valid_pixels']
                strength = option['change_strength']
                if (source not in ('change_outside_mask', 'model_candidate')
                        or type(changed) is not int or type(valid) is not int or not 0 <= changed <= valid
                        or type(strength) not in (float, int) or not math.isfinite(strength) or strength < 0):
                    raise ValueError('Invalid active-search evidence')
                counts.update(source=source, change_pixels=changed, valid_pixels=valid,
                              change_strength=round(strength, 5))
            result.append({'id': ident, **counts})
    if len({row['id'] for row in result}) != len(result):
        raise ValueError('Duplicate decision alias')
    return result


def read_action(text, allowed):
    text = text.strip()
    if text in allowed:
        return text
    fenced = re.fullmatch(r'\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60', text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    result = json.loads(text)
    if not isinstance(result, dict) or set(result) != {'action'} or result['action'] not in allowed:
        raise ValueError('Decision outside the action list')
    return result['action']


class DecisionRejected(RuntimeError):
    def __init__(self, step):
        self.details = {'step_status': step.status, 'finish_reasons': step.finish_reasons,
                        'validation_errors': step.validation_errors}
        provider_status = re.search(r'Error code:\s*(\d{3})', str(step.output))
        if provider_status:
            self.details['provider_http_status'] = int(provider_status.group(1))
        output = str(step.output).lower()
        if 'connection error' in output or 'timed out' in output:
            self.details['backend_error'] = 'connection_or_timeout'
        super().__init__('Agent decision was incomplete or invalid')


class DecisionCoordinator(AgentCoordinator):
    """Run one role against a fixed action list, without a second dispatch call."""

    def __init__(self, model, role, instruction, allowed):
        super().__init__(model)
        agent = ChatAgent(
            system_message=instruction + '只输出一个允许的动作编号，例如 roi_1，不加解释。',
            model=model, retry_attempts=1, token_limit=2048)
        self.register_worker('Choose one admissible action', agent, role)
        self.role = role
        self.set_step_validator(lambda _, result: self._validate(result, allowed))

    @staticmethod
    def _validate(result, allowed):
        try:
            read_action(result, allowed)
        except (TypeError, ValueError):
            return ['invalid_monitoring_action']
        return []

    def _dispatch(self, refined_task, image_path=None):
        return [{'agent': 0, 'name': self.role, 'subtask': 'Choose one provided action.'}]


def execute_decision(stage, options, model):
    evidence = project_evidence(stage, options)
    role, instruction = TASKS[stage]
    choices = [row['id'] for row in evidence] + (['skip'] if stage != 'pair' else [])
    coordinator = DecisionCoordinator(model, role, instruction, choices)
    trace = coordinator.run_with_trace(json.dumps({'allowed_actions': choices, 'facts': evidence},
                                                   ensure_ascii=False))
    if len(trace.agent_steps) != 1:
        raise RuntimeError('Expected one bounded agent step')
    if trace.agent_steps[0].status != 'complete':
        raise DecisionRejected(trace.agent_steps[0])
    return {'role': role, 'action': read_action(trace.final_answer, choices), 'evidence': evidence}


def live_decision(stage, options, *, transport=None):
    evidence = project_evidence(stage, options)
    load_dotenv(ROOT / '.env', override=False)
    url = (os.environ.get('QWEN_BASE_URL') or os.environ.get('QWEN_API_BASE_URL')
           or 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    endpoint = urlsplit(url)
    if (endpoint.scheme, endpoint.hostname, endpoint.path.rstrip('/')) != (
            'https', PROVIDER, '/compatible-mode/v1') or endpoint.query or endpoint.username:
        raise RuntimeError('Monitoring acceptance requires the approved DashScope endpoint')
    api_key = os.environ.get('QWEN_API_KEY')
    if not api_key:
        raise RuntimeError('DashScope credentials are unavailable')
    model_name = load_config().get('report_workflow', {}).get('model', DEFAULT_MODEL)
    sent = 0
    http_status = None

    def text_only(content):
        return isinstance(content, str) or (
            isinstance(content, list) and all(isinstance(part, dict) and set(part) == {'type', 'text'}
                                              and part['type'] == 'text' and isinstance(part['text'], str)
                                              for part in content))

    def gate(request):
        nonlocal sent
        if (request.method, request.url.scheme, request.url.host, request.url.path) != (
                'POST', 'https', PROVIDER, '/compatible-mode/v1/chat/completions') or sent:
            raise RuntimeError('Outbound request exceeds this decision allowance')
        body = json.loads(request.content)
        if body.get('tools') or any(not text_only(msg.get('content')) for msg in body['messages']):
            raise RuntimeError('Only plain-text monitoring messages are allowed')
        sent += 1

    def record_status(response):
        nonlocal http_status
        http_status = response.status_code

    with httpx.Client(event_hooks={'request': [gate], 'response': [record_status]},
                      follow_redirects=False, trust_env=False, transport=transport) as http:
        client = OpenAI(api_key=api_key, base_url=url,
                        http_client=http, max_retries=0, timeout=40)
        model = OpenAICompatibleModel(model_type=model_name,
                                     api_key=api_key,
                                     model_config_dict={'temperature': 0, 'max_tokens': 192,
                                                        'extra_body': {'enable_thinking': False}},
                                     token_counter=ByteCounter(), url=url, client=client)
        try:
            result = execute_decision(stage, evidence, model)
        except DecisionRejected as exc:
            return {'status': 'blocked', 'http_requests': sent, 'reason': 'agent_step_rejected',
                    'http_status': http_status, **exc.details}
        except (ValueError, RuntimeError) as exc:
            return {'status': 'blocked', 'http_requests': sent, 'reason': 'agent_step_rejected',
                    'error_type': type(exc).__name__}
    return {**result, 'status': 'complete', 'http_requests': sent, 'http_status': http_status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=TASKS)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = live_decision(args.stage, json.load(sys.stdin))
    print('DECISION_JSON ' + json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
