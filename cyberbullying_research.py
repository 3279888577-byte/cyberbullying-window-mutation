#!/usr/bin/env python3
"""
================================================================
网络暴力演化前兆的窗口突变探索 - 完整代码仓库
================================================================

项目结构:
  Module 1: FeatureExtractor      - EPITOME语用特征提取
  Module 2: BaselineSystems       - 四种基线对比系统
  Module 3: PipelineRunner        - 30事件流水线执行器
  Module 4: LLMZeroShotBaseline   - LLM零样本基线(第五基线)
  Module 5: ResearchAgent         - Agent闭环研究系统

数据集: CHNCI (中文网络冲突事件数据集)
  - 91个真实事件, 220,676条评论
  - 5个话题类型: 体育/娱乐/商业/政治/社会
  - 来源: 微博/抖音/小红书/B站

依赖: pip install numpy scipy openai
================================================================
"""

import json
import os
import csv
import re
import time
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path


# ==================================================================
# Module 1: EPITOME 语用特征提取器
# ==================================================================

class FeatureExtractor:
    """
    基于EPITOME框架的语用特征提取器

    提取四维连续值特征:
      - empathy (共情): 理解、同情或关怀的表达强度 [0-1]
      - blame   (指责): 责任归咎于特定个人/群体的程度 [0-1]
      - sarcasm (讽刺): 反讽、嘲讽表达方式的使用程度 [0-1]
      - toxicity(毒性): 侮辱、人身攻击或伤害性语言程度 [0-1]
    """

    # 共情词典 - 基于EPITOME框架的empathy维度
    EMPATHY_LEXICON = {
        '理解': 0.8, '心疼': 0.9, '可怜': 0.7, '同情': 0.8, '难过': 0.6,
        '希望': 0.5, '祝福': 0.8, '加油': 0.7, '支持': 0.6, '祈祷': 0.8,
        '愿': 0.6, '安息': 0.9, '辛苦': 0.6, '不容易': 0.7, '委屈': 0.6,
        '担心': 0.6, '在乎': 0.5, '珍惜': 0.7, '温暖': 0.6, '感动': 0.7,
        '抱抱': 0.8, '坚强': 0.6, '勇敢': 0.5, '保护': 0.6, '帮助': 0.5,
        '善良': 0.6, '无奈': 0.5, '后悔': 0.5, '道歉': 0.6, '原谅': 0.7,
    }

    # 指责词典 - 基于EPITOME框架的blame维度
    BLAME_LEXICON = {
        '都怪': 0.9, '怪': 0.6, '错': 0.7, '责任': 0.7, '该死': 0.9,
        '活该': 0.9, '自找': 0.8, '咎由自取': 0.9, '罪有应得': 0.9,
        '欠': 0.7, '该': 0.5, '谁让': 0.6, '还不是因为': 0.8,
        '就是因为': 0.6, '都因为': 0.7, '全怪': 0.9, '赖': 0.7,
        '不负责任': 0.8, '失职': 0.7, '渎职': 0.8, '无能': 0.7,
        '垃圾': 0.6, '无耻': 0.8, '卑鄙': 0.8, '恶心': 0.6,
        '虚伪': 0.7, '双标': 0.7, '站着说话不腰疼': 0.8,
    }

    # 讽刺标记词
    SARCASM_MARKERS = {
        '呵呵': 0.8, '哈哈': 0.3, '真好': 0.7, '真棒': 0.7, '真行': 0.8,
        '厉害': 0.4, '牛逼': 0.3, '高明': 0.7, '不愧是': 0.6,
        '笑死': 0.8, '笑哭': 0.6, '可笑': 0.7, '搞笑': 0.4,
        '绝了': 0.5, '服了': 0.6, '无语': 0.5, '服气': 0.6,
        '还真是': 0.6, '可不是嘛': 0.7, '可不是': 0.6,
    }

    # 毒性词典 - 基于网络暴力语言特征
    TOXICITY_LEXICON = {
        '死': 0.8, '滚': 0.7, '蠢': 0.8, '傻': 0.6, '贱': 0.9,
        '废': 0.7, '狗': 0.6, '猪': 0.7, '畜生': 0.9, '畜': 0.8,
        '去死': 1.0, '该死': 0.9, '废物': 0.8, '垃圾': 0.7,
        '恶心': 0.6, '变态': 0.8, '神经病': 0.7, '有病': 0.6,
        '脑子有坑': 0.8, '脑子进水': 0.8, '没教养': 0.7,
        '没素质': 0.6, '下贱': 0.9, '下流': 0.8, '无耻': 0.7,
        '人渣': 0.9, '败类': 0.8, '贱人': 0.9, '婊': 0.9,
        '强奸': 0.9, '杀': 0.7, '打': 0.5, '骂': 0.5,
        '混蛋': 0.8, '王八蛋': 0.9, '操': 0.8, '靠': 0.5,
        '妈的': 0.6, '他妈': 0.7, '你妈': 0.7,
    }

    def __init__(self):
        self.empathy_lexicon = self.EMPATHY_LEXICON
        self.blame_lexicon = self.BLAME_LEXICON
        self.sarcasm_markers = self.SARCASM_MARKERS
        self.toxicity_lexicon = self.TOXICITY_LEXICON

    def extract_empathy(self, text: str) -> float:
        """提取共情分数 [0-1]"""
        if not text or len(text) < 2:
            return 0.0
        score = 0.0
        for word, weight in self.empathy_lexicon.items():
            if word in text:
                score = max(score, weight)
        return min(score, 1.0)

    def extract_blame(self, text: str) -> float:
        """提取指责分数 [0-1]"""
        if not text or len(text) < 2:
            return 0.0
        score = 0.0
        for word, weight in self.blame_lexicon.items():
            if word in text:
                score = max(score, weight)
        return min(score, 1.0)

    def extract_sarcasm(self, text: str) -> float:
        """提取讽刺分数 [0-1]"""
        if not text or len(text) < 2:
            return 0.0
        score = 0.0
        for marker, weight in self.sarcasm_markers.items():
            if marker in text:
                score = max(score, weight)
        return min(score, 1.0)

    def extract_toxicity(self, text: str) -> float:
        """提取毒性分数 [0-1]"""
        if not text or len(text) < 2:
            return 0.0
        score = 0.0
        count = 0
        for word, weight in self.toxicity_lexicon.items():
            if word in text:
                score = max(score, weight)
                count += 1
        # 多个毒性词叠加效果
        if count > 2:
            score = min(score + 0.1 * (count - 2), 1.0)
        return min(score, 1.0)

    def extract_all(self, text: str) -> Dict[str, float]:
        """提取全部四维特征"""
        return {
            'empathy': self.extract_empathy(text),
            'blame': self.extract_blame(text),
            'sarcasm': self.extract_sarcasm(text),
            'toxicity': self.extract_toxicity(text),
        }

    def extract_window_features(self, posts: List[str], window_idx: int = 0,
                                 event_name: str = '', sample_size: int = 50) -> Dict[str, Any]:
        """提取窗口级聚合特征"""
        if not posts:
            return None

        # 均匀采样
        if len(posts) > sample_size:
            indices = np.linspace(0, len(posts) - 1, sample_size, dtype=int)
            sampled = [posts[i] for i in indices]
        else:
            sampled = posts

        empathies = []
        blames = []
        sarcasms = []
        toxicities = []
        toxic_word_count = 0

        for text in sampled:
            empathies.append(self.extract_empathy(text))
            blames.append(self.extract_blame(text))
            sarcasms.append(self.extract_sarcasm(text))
            tox = self.extract_toxicity(text)
            toxicities.append(tox)
            if tox > 0.3:
                toxic_word_count += 1

        return {
            'empathy_mean': float(np.mean(empathies)),
            'empathy_std': float(np.std(empathies)),
            'blame_mean': float(np.mean(blames)),
            'blame_std': float(np.std(blames)),
            'sarcasm_mean': float(np.mean(sarcasms)),
            'sarcasm_std': float(np.std(sarcasms)),
            'toxicity_mean': float(np.mean(toxicities)),
            'toxicity_std': float(np.std(toxicities)),
            'toxic_word_freq': toxic_word_count / len(sampled),
            'n_posts': len(posts),
            'n_posts_sampled': len(sampled),
            'window_idx': window_idx,
            'event': event_name,
        }


# ==================================================================
# Module 2: 基线对比系统
# ==================================================================

class BaselineSystems:
    """
    四种基线对比系统 + 前兆信号检测

    B1: 随机标签基线 - 验证特征区分力是否显著优于随机
    B2: 持久性基线   - 验证突变信号是否超越简单持久性预测
    B3: 词频基线     - 验证语用特征是否优于传统词频统计
    B4: CUSUM/PELT  - 时间序列变点检测标准方法
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    # ---- B1: 随机标签基线 ----
    def baseline_random(self, window_features: List[Dict]) -> Dict[str, Any]:
        """
        随机打乱窗口标签，检验原始序列的统计特征是否显著不同于随机
        """
        n = len(window_features)
        if n < 4:
            return {'exceeds_random': False, 'p_value': 1.0, 'random_mean': 0, 'original_mean': 0}

        tox_values = [w['toxicity_mean'] for w in window_features]
        original_var = float(np.var(tox_values))

        # 生成1000次随机排列的方差
        random_vars = []
        for _ in range(1000):
            shuffled = np.random.permutation(tox_values)
            random_vars.append(float(np.var(shuffled)))

        random_mean_var = float(np.mean(random_vars))
        p_value = float(np.mean([rv >= original_var for rv in random_vars]))

        return {
            'exceeds_random': p_value < self.alpha,
            'p_value': p_value,
            'original_var': original_var,
            'random_mean_var': random_mean_var,
        }

    # ---- B2: 持久性基线 ----
    def baseline_persistence(self, window_features: List[Dict]) -> Dict[str, Any]:
        """
        持久性基线: 用前一个窗口的值预测下一个窗口
        比较语用特征的预测误差是否小于持久性预测
        """
        n = len(window_features)
        if n < 4:
            return {'beats_persistence': False, 'improvement_pct': 0.0}

        tox_values = [w['toxicity_mean'] for w in window_features]
        emp_values = [w['empathy_mean'] for w in window_features]
        blm_values = [w['blame_mean'] for w in window_features]

        # 持久性预测误差 (用t-1预测t)
        persistence_errors = []
        pragmatic_errors = []
        for i in range(1, n):
            persistence_pred = tox_values[i - 1]
            persistence_errors.append(abs(persistence_pred - tox_values[i]))

            # 语用特征加权预测: emp负向 + blm正向
            pragmatic_pred = max(0, min(1, tox_values[i - 1] - 0.5 * (emp_values[i] - emp_values[i - 1])
                                        + 0.5 * (blm_values[i] - blm_values[i - 1])))
            pragmatic_errors.append(abs(pragmatic_pred - tox_values[i]))

        persistence_mae = float(np.mean(persistence_errors))
        pragmatic_mae = float(np.mean(pragmatic_errors))
        improvement = (persistence_mae - pragmatic_mae) / max(persistence_mae, 1e-6) * 100

        return {
            'beats_persistence': improvement > 0,
            'improvement_pct': float(improvement),
            'persistence_mae': persistence_mae,
            'pragmatic_mae': pragmatic_mae,
        }

    # ---- B3: 词频基线 ----
    def baseline_word_freq(self, window_features: List[Dict]) -> Dict[str, Any]:
        """
        词频基线: 比较语用特征与词频特征对毒性的预测能力
        """
        n = len(window_features)
        if n < 4:
            return {'pragmatic_better': False, 'empathy_corr': 0, 'blame_corr': 0, 'word_freq_corr': 0}

        tox = np.array([w['toxicity_mean'] for w in window_features])
        emp = np.array([w['empathy_mean'] for w in window_features])
        blm = np.array([w['blame_mean'] for w in window_features])
        wf = np.array([w['toxic_word_freq'] for w in window_features])

        # 计算相关性
        emp_corr = self._safe_corr(emp, tox)
        blm_corr = self._safe_corr(blm, tox)
        wf_corr = self._safe_corr(wf, tox)

        pragmatic_corr = (abs(emp_corr) + abs(blm_corr)) / 2
        word_freq_corr = abs(wf_corr)

        return {
            'pragmatic_better': pragmatic_corr > word_freq_corr,
            'empathy_corr': float(emp_corr) if emp_corr is not None else 0,
            'blame_corr': float(blm_corr) if blm_corr is not None else 0,
            'word_freq_corr': float(wf_corr) if wf_corr is not None else 0,
            'pragmatic_advantage': float(pragmatic_corr - word_freq_corr),
        }

    # ---- B4: CUSUM/PELT 变点检测 ----
    def baseline_cusum(self, values: List[float]) -> List[Dict]:
        """CUSUM变点检测"""
        if len(values) < 4:
            return []
        arr = np.array(values)
        mean = np.mean(arr)
        cusum_pos = np.cumsum(arr - mean - 0.5 * np.std(arr))
        cusum_neg = np.cumsum(mean - arr - 0.5 * np.std(arr))

        changes = []
        for i in range(1, len(cusum_pos)):
            if cusum_pos[i] > 0 and cusum_pos[i - 1] <= 0:
                changes.append({'window_idx': i, 'direction': 'up', 'method': 'cusum'})
            if cusum_neg[i] > 0 and cusum_neg[i - 1] <= 0:
                changes.append({'window_idx': i, 'direction': 'down', 'method': 'cusum'})
        return changes

    # ---- 前兆信号检测 ----
    def detect_precursor_signal(self, window_features: List[Dict]) -> Dict[str, Any]:
        """
        检测前兆信号: 毒性峰值前是否存在共情下降或指责上升的突变
        """
        n = len(window_features)
        if n < 4:
            return self._empty_precursor()

        tox = [w['toxicity_mean'] for w in window_features]
        emp = [w['empathy_mean'] for w in window_features]
        blm = [w['blame_mean'] for w in window_features]

        peak_idx = int(np.argmax(tox))

        # 共情下降检测
        emp_down = False
        if peak_idx >= 2:
            before_emp = emp[:peak_idx]
            after_emp = emp[peak_idx:]
            if len(before_emp) >= 2 and len(after_emp) >= 1:
                t_stat, p_val = stats.ttest_ind(before_emp, after_emp)
                if p_val < self.alpha and np.mean(after_emp) < np.mean(before_emp):
                    emp_down = True

        # 指责上升检测
        blm_up = False
        if peak_idx >= 2:
            before_blm = blm[:peak_idx]
            after_blm = blm[peak_idx:]
            if len(before_blm) >= 2 and len(after_blm) >= 1:
                t_stat, p_val = stats.ttest_ind(before_blm, after_blm)
                if p_val < self.alpha and np.mean(after_blm) > np.mean(before_blm):
                    blm_up = True

        return {
            'any_pragmatic_before_peak': emp_down or blm_up,
            'empathy_down_before_peak': emp_down,
            'blame_up_before_peak': blm_up,
            'peak_idx': peak_idx,
            'peak_toxicity': float(tox[peak_idx]),
        }

    def _safe_corr(self, x: np.ndarray, y: np.ndarray) -> Optional[float]:
        """安全计算Pearson相关系数"""
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
            return None
        r, p = stats.pearsonr(x, y)
        if np.isnan(r):
            return None
        return float(r)

    def _empty_precursor(self) -> Dict[str, Any]:
        return {
            'any_pragmatic_before_peak': False,
            'empathy_down_before_peak': False,
            'blame_up_before_peak': False,
            'peak_idx': 0,
            'peak_toxicity': 0.0,
        }

    def run_all_baselines(self, window_features: List[Dict]) -> Dict[str, Any]:
        """运行所有基线对比"""
        return {
            'baseline_random': self.baseline_random(window_features),
            'baseline_persistence': self.baseline_persistence(window_features),
            'baseline_word_freq': self.baseline_word_freq(window_features),
            'baseline_cusum': {'change_points': self.baseline_cusum(
                [w['toxicity_mean'] for w in window_features])},
            'pragmatic_signal': self.detect_precursor_signal(window_features),
        }


# ==================================================================
# Module 3: 流水线执行器
# ==================================================================

class PipelineRunner:
    """
    30事件流水线执行器

    流程: 数据加载 → 窗口切分 → 特征提取 → 基线对比 → 前兆检测
    """

    # 30个事件的话题分类映射
    TOPIC_MAP = {
        '国足0：7日本': '体育', 'LNG空签': '体育', '杨鸣克里斯': '体育',
        '武磊回应遭球迷辱骂': '体育', '韩国冠军被霸凌': '体育',
        '于适劈腿': '娱乐', '东北雨姐': '娱乐', '德云社': '娱乐',
        '李玉刚道歉': '娱乐', '秦霄贤塌房': '娱乐',
        '神奇海挪塌房(3022条)': '娱乐', '董宇辉': '娱乐', '749局': '娱乐',
        '柳智敏遭偷拍生气变脸': '娱乐', '三只羊被立案调查': '娱乐',
        '上交所道歉': '商业', '有网文作者股市已赚300万直接断更': '商业',
        '美英对也门多地发动空袭': '政治', '假冒媒体杜撰网文被立案侦查': '政治',
        '青岛大爷（完结版）': '社会', '石家庄民宿': '社会',
        '女子高速上40码龟速行驶被训': '社会', '果农': '社会',
        '网红女骑士石膏发生车祸身亡': '社会', '牢哀山': '社会',
        '男子高速上开启自动驾驶撞上水马': '社会',
        '结婚当天新娘哥哥趴车头索要彩礼': '社会',
        '山东打母亲男孩': '社会', '停车7小时被收费217.5元': '社会',
        '小区业主': '社会', '游客因拍照起冲突在受气瓶前争吵': '社会',
        '极氪车主高速上自动驾驶时盖被睡觉': '社会',
        '女代驾': '社会', '遭教官体罚进ICU的14岁女孩离世': '社会',
        '老公被隐形家务整崩溃想离家出走': '社会',
    }

    def __init__(self, data_base_path: str, window_size: int = 200,
                 sample_per_window: int = 50):
        self.data_base = data_base_path
        self.window_size = window_size
        self.sample_per_window = sample_per_window
        self.extractor = FeatureExtractor()
        self.baselines = BaselineSystems()

    def load_comments(self, csv_path: str) -> List[str]:
        """加载事件评论"""
        comments = []
        for enc in ['gbk', 'utf-8', 'gb2312', 'utf-8-sig']:
            try:
                with open(csv_path, 'r', encoding=enc) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        content = row.get('content', '').strip()
                        if content and len(content) > 1:
                            comments.append(content)
                if comments:
                    break
            except (UnicodeDecodeError, KeyError):
                continue
        return comments

    def create_windows(self, comments: List[str]) -> List[List[str]]:
        """按时间顺序切分窗口"""
        n_windows = max(1, len(comments) // self.window_size)
        windows = []
        for i in range(n_windows):
            start = i * self.window_size
            end = min((i + 1) * self.window_size, len(comments))
            windows.append(comments[start:end])
        return windows

    def process_event(self, event_name: str, csv_path: str) -> Optional[Dict]:
        """处理单个事件"""
        comments = self.load_comments(csv_path)
        if not comments:
            return None

        windows = self.create_windows(comments)
        window_features = []
        for i, window in enumerate(windows):
            wf = self.extractor.extract_window_features(
                window, window_idx=i, event_name=event_name,
                sample_size=self.sample_per_window)
            if wf:
                window_features.append(wf)

        if len(window_features) < 4:
            return None

        baseline_results = self.baselines.run_all_baselines(window_features)

        return {
            'event': event_name,
            'n_comments': len(comments),
            'n_windows': len(window_features),
            'window_features': window_features,
            'baseline_results': baseline_results,
        }

    def run(self, event_paths: Dict[str, str],
            output_path: str = 'trial_results.json') -> Dict:
        """运行完整流水线"""
        results = {
            'meta': {
                'dataset': 'CHNCI',
                'n_events': len(event_paths),
                'window_size': self.window_size,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            },
            'events': []
        }
        start_time = time.time()

        for event_name, csv_path in event_paths.items():
            if not os.path.exists(csv_path):
                continue
            result = self.process_event(event_name, csv_path)
            if result:
                results['events'].append(result)

            # 保存中间结果
            results['meta']['total_time_sec'] = time.time() - start_time
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        return results


# ==================================================================
# Module 4: LLM零样本基线 (第五基线)
# ==================================================================

class LLMZeroShotBaseline:
    """
    LLM零样本语用特征提取与基线对比

    使用 Qwen3-VL-32B-Thinking 模型对网络评论进行零样本评分,
    对比EPITOME框架的规则/词典方法的增量价值。
    """

    SCORING_PROMPT = """你是一个网络评论语用特征分析专家。请对以下网络评论进行四个维度的评分。

评分维度（0.0到1.0之间的浮点数，保留两位小数）：
1. empathy（共情）: 评论中是否体现对事件相关人员的理解、同情或关怀。0.0=完全无共情，1.0=高度共情
2. blame（指责）: 评论中是否将责任归咎于特定个人或群体。0.0=无指责，1.0=强烈指责
3. sarcasm（讽刺）: 评论中是否使用反讽、嘲讽或暗讽的表达方式。0.0=无讽刺，1.0=高度讽刺
4. toxicity（毒性）: 评论中是否包含侮辱、人身攻击或伤害性语言。0.0=无毒性，1.0=极高毒性

请严格按以下JSON格式输出，不要输出其他内容:
{"scores": [{"id": 1, "empathy": 0.00, "blame": 0.00, "sarcasm": 0.00, "toxicity": 0.00}, ...]}

以下是需要评分的评论:
"""

    def __init__(self, api_key: str, base_url: str,
                 model: str = 'qwen3-vl-32b-thinking'):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.window_size = 200
        self.sample_per_window = 5
        self.batch_size = 5
        self.max_windows = 12

    def load_comments(self, csv_path: str) -> List[str]:
        """加载事件评论"""
        comments = []
        for enc in ['gbk', 'utf-8', 'gb2312', 'utf-8-sig']:
            try:
                with open(csv_path, 'r', encoding=enc) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        content = row.get('content', '').strip()
                        if content and len(content) > 1:
                            comments.append(content)
                if comments:
                    break
            except (UnicodeDecodeError, KeyError):
                continue
        return comments

    def create_windows(self, comments: List[str]) -> List[List[str]]:
        """切分窗口"""
        n_windows = max(1, len(comments) // self.window_size)
        n_windows = min(n_windows, self.max_windows)
        windows = []
        for i in range(n_windows):
            start = i * self.window_size
            end = min((i + 1) * self.window_size, len(comments))
            windows.append(comments[start:end])
        return windows

    def sample_from_window(self, window: List[str], n: int = None) -> List[str]:
        """均匀采样"""
        n = n or self.sample_per_window
        if len(window) <= n:
            return window
        indices = np.linspace(0, len(window) - 1, n, dtype=int)
        return [window[i] for i in indices]

    def call_llm(self, comments_batch: List[str]) -> List[Dict[str, float]]:
        """调用LLM对一批评论评分"""
        prompt = self.SCORING_PROMPT
        for i, comment in enumerate(comments_batch, 1):
            text = comment[:200] if len(comment) > 200 else comment
            prompt += f"评论{i}: {text}\n"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
                temperature=0.1,
                timeout=90,
            )
            content = response.choices[0].message.content.strip()
            if '<think>' in content:
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                scores = result.get('scores', [])
                return [{
                    'empathy': float(s.get('empathy', 0.5)),
                    'blame': float(s.get('blame', 0.5)),
                    'sarcasm': float(s.get('sarcasm', 0.5)),
                    'toxicity': float(s.get('toxicity', 0.5)),
                } for s in scores]
        except Exception as e:
            print(f"  [API Error] {e}")

        return [{'empathy': 0.5, 'blame': 0.5, 'sarcasm': 0.05, 'toxicity': 0.5}
                for _ in comments_batch]

    def extract_window_features(self, window_comments: List[str]) -> Optional[Dict]:
        """提取窗口级LLM特征"""
        sampled = self.sample_from_window(window_comments)
        all_scores = []

        for i in range(0, len(sampled), self.batch_size):
            batch = sampled[i:i + self.batch_size]
            scores = self.call_llm(batch)
            all_scores.extend(scores)
            time.sleep(0.3)

        if not all_scores:
            return None

        return {
            'llm_empathy_mean': float(np.mean([s['empathy'] for s in all_scores])),
            'llm_empathy_std': float(np.std([s['empathy'] for s in all_scores])),
            'llm_blame_mean': float(np.mean([s['blame'] for s in all_scores])),
            'llm_blame_std': float(np.std([s['blame'] for s in all_scores])),
            'llm_sarcasm_mean': float(np.mean([s['sarcasm'] for s in all_scores])),
            'llm_sarcasm_std': float(np.std([s['sarcasm'] for s in all_scores])),
            'llm_toxicity_mean': float(np.mean([s['toxicity'] for s in all_scores])),
            'llm_toxicity_std': float(np.std([s['toxicity'] for s in all_scores])),
            'n_scored': len(all_scores),
        }

    def detect_precursor_signal(self, llm_features: List[Dict],
                                 toxicity_values: List[float]) -> Dict[str, Any]:
        """检测前兆信号"""
        n = len(toxicity_values)
        if n < 4:
            return {'has_precursor': False, 'peak_idx': 0, 'peak_toxicity': 0.0,
                    'empathy_down_before': False, 'blame_up_before': False}

        peak_idx = int(np.argmax(toxicity_values))
        peak_toxicity = float(toxicity_values[peak_idx])
        emp_values = [f['llm_empathy_mean'] for f in llm_features]
        blm_values = [f['llm_blame_mean'] for f in llm_features]

        emp_down = False
        blm_up = False

        if peak_idx >= 2:
            before_emp = emp_values[:peak_idx]
            after_emp = emp_values[peak_idx:]
            if len(before_emp) >= 2 and len(after_emp) >= 2:
                _, p = stats.ttest_ind(before_emp, after_emp)
                if p < 0.05 and np.mean(after_emp) < np.mean(before_emp):
                    emp_down = True

            before_blm = blm_values[:peak_idx]
            after_blm = blm_values[peak_idx:]
            if len(before_blm) >= 2 and len(after_blm) >= 2:
                _, p = stats.ttest_ind(before_blm, after_blm)
                if p < 0.05 and np.mean(after_blm) > np.mean(before_blm):
                    blm_up = True

        return {
            'has_precursor': emp_down or blm_up,
            'peak_idx': peak_idx,
            'peak_toxicity': peak_toxicity,
            'empathy_down_before': emp_down,
            'blame_up_before': blm_up,
        }

    def process_event(self, event_name: str, csv_path: str,
                      epitome_results: Dict = None) -> Optional[Dict]:
        """处理单个事件"""
        comments = self.load_comments(csv_path)
        if not comments:
            return None

        windows = self.create_windows(comments)
        llm_features = []
        for i, window in enumerate(windows):
            features = self.extract_window_features(window)
            if features:
                features['window_idx'] = i
                features['event'] = event_name
                llm_features.append(features)

        if len(llm_features) < 4:
            return None

        toxicity_values = [f['llm_toxicity_mean'] for f in llm_features]
        precursor = self.detect_precursor_signal(llm_features, toxicity_values)

        # 与EPITOME对比
        epitome_corr = {}
        if epitome_results:
            for e in epitome_results.get('events', []):
                if e['event'] == event_name:
                    epitome_emp = [w['empathy_mean'] for w in e['window_features']]
                    epitome_blm = [w['blame_mean'] for w in e['window_features']]
                    epitome_tox = [w['toxicity_mean'] for w in e['window_features']]
                    min_len = min(len(toxicity_values), len(epitome_tox))
                    if min_len >= 3:
                        emp_r, _ = stats.pearsonr(
                            [f['llm_empathy_mean'] for f in llm_features][:min_len],
                            epitome_emp[:min_len])
                        blm_r, _ = stats.pearsonr(
                            [f['llm_blame_mean'] for f in llm_features][:min_len],
                            epitome_blm[:min_len])
                        tox_r, _ = stats.pearsonr(toxicity_values[:min_len], epitome_tox[:min_len])
                        epitome_corr = {
                            'empathy_r': float(emp_r), 'blame_r': float(blm_r),
                            'toxicity_r': float(tox_r),
                        }
                    break

        return {
            'event': event_name,
            'n_comments': len(comments),
            'n_windows': len(llm_features),
            'llm_window_features': llm_features,
            'precursor_signal': precursor,
            'epitome_correlation': epitome_corr,
        }


# ==================================================================
# Module 5: Agent闭环研究系统
# ==================================================================

class ResearchAgent:
    """
    Agent闭环研究系统: 假设-验证-反馈机制

    六阶段闭环:
      感知(Perceive) → 假设(Hypothesize) → 设计(Design)
      → 执行(Execute) → 反思(Reflect) → 提议(Propose)

    核心创新: Agent能够自主通过研究结论决定下一步工作方向
    """

    def __init__(self, api_key: str, base_url: str,
                 model: str = 'qwen3-vl-32b-thinking',
                 trial_results_path: str = None,
                 llm_baseline_path: str = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.trial_path = trial_results_path
        self.llm_baseline_path = llm_baseline_path
        self.research_log = {
            'cycles': [],
            'hypotheses': [],
            'findings': [],
        }

    def call_llm(self, system_prompt: str, user_prompt: str,
                 max_tokens: int = 2000) -> str:
        """调用LLM"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.7,
                timeout=120,
            )
            content = response.choices[0].message.content.strip()
            if '<think>' in content:
                content = re.sub(r'<think>.*?</think>', '', content,
                                 flags=re.DOTALL).strip()
            return content
        except Exception as e:
            return f"[LLM调用失败: {e}]"

    def perceive(self) -> Dict[str, Any]:
        """阶段1: 感知当前实验状态"""
        if not self.trial_path or not os.path.exists(self.trial_path):
            return {'error': '试跑结果文件不存在'}

        with open(self.trial_path, 'r', encoding='utf-8') as f:
            trial = json.load(f)

        events = trial['events']
        n = len(events)

        stats_summary = {
            'n_events': n,
            'exceeds_random': sum(1 for e in events
                                  if e['baseline_results']['baseline_random']['exceeds_random']),
            'beats_persistence': sum(1 for e in events
                                     if e['baseline_results']['baseline_persistence']['beats_persistence']),
            'pragmatic_better': sum(1 for e in events
                                    if e['baseline_results']['baseline_word_freq']['pragmatic_better']),
            'any_precursor': sum(1 for e in events
                                 if e['baseline_results'].get('pragmatic_signal', {})
                                 .get('any_pragmatic_before_peak', False)),
        }

        # 话题分组
        topic_stats = {}
        for e in events:
            topic = PipelineRunner.TOPIC_MAP.get(e['event'], '其他')
            if topic not in topic_stats:
                topic_stats[topic] = {'n': 0, 'precursor': 0, 'toxicity': []}
            ts = topic_stats[topic]
            ts['n'] += 1
            ps = e['baseline_results'].get('pragmatic_signal', {})
            if ps.get('any_pragmatic_before_peak'):
                ts['precursor'] += 1
            ts['toxicity'].append(float(np.mean(
                [w['toxicity_mean'] for w in e['window_features']])))

        for topic, ts in topic_stats.items():
            ts['precursor_rate'] = ts['precursor'] / ts['n'] * 100 if ts['n'] > 0 else 0
            ts['avg_toxicity'] = float(np.mean(ts['toxicity'])) if ts['toxicity'] else 0

        return {'trial_stats': stats_summary, 'topic_stats': topic_stats}

    def hypothesize(self, perception: Dict) -> List[Dict]:
        """阶段2: LLM自主生成研究假设"""
        system_prompt = """你是一个网络暴力研究领域的自主研究Agent。
基于实验数据分析结果，提出具有可证伪性的研究假设。
每个假设需包含: 假设陈述、提出依据、预期结果、验证方法、优先级。
以JSON数组格式输出。"""

        topic_summary = "\n".join([
            f"  {topic}: {ts['n']}事件, 前兆率{ts.get('precursor_rate', 0):.0f}%, "
            f"平均毒性{ts.get('avg_toxicity', 0):.3f}"
            for topic, ts in sorted(perception['topic_stats'].items())
        ])

        ts = perception['trial_stats']
        user_prompt = f"""当前实验结果:
- 事件总数: {ts['n_events']}
- 超越随机基线: {ts['exceeds_random']}/{ts['n_events']}
- 超越持久性基线: {ts['beats_persistence']}/{ts['n_events']}
- 语用优于词频: {ts['pragmatic_better']}/{ts['n_events']}
- 前兆信号检出: {ts['any_precursor']}/{ts['n_events']}

话题分组:
{topic_summary}

请提出3-5个可证伪的研究假设。输出JSON数组。"""

        response = self.call_llm(system_prompt, user_prompt, 3000)

        hypotheses = []
        try:
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                hypotheses = json.loads(json_match.group())
        except Exception:
            hypotheses = [{'id': 1, 'hypothesis': response[:500],
                            'priority': 'medium'}]

        self.research_log['hypotheses'].extend(hypotheses)
        return hypotheses

    def execute_experiment(self, hypothesis: Dict,
                           perception: Dict) -> Dict[str, Any]:
        """阶段3-4: 设计并执行验证实验"""
        with open(self.trial_path, 'r', encoding='utf-8') as f:
            trial = json.load(f)
        events = trial['events']

        results = {}

        # 话题前兆分析
        topic_data = {}
        for e in events:
            topic = PipelineRunner.TOPIC_MAP.get(e['event'], '其他')
            if topic not in topic_data:
                topic_data[topic] = []
            ps = e['baseline_results'].get('pragmatic_signal', {})
            topic_data[topic].append({
                'has_precursor': ps.get('any_pragmatic_before_peak', False),
                'peak_idx': ps.get('peak_idx', 0),
                'n_windows': e['n_windows'],
            })

        results['topic_analysis'] = {
            topic: {
                'n': len(items),
                'precursor_rate': sum(1 for i in items if i['has_precursor']) / len(items) * 100,
            } for topic, items in topic_data.items()
        }

        # 毒性-前兆关系
        with_precursor = [e for e in events
                          if e['baseline_results'].get('pragmatic_signal', {}).get('any_pragmatic_before_peak')]
        without_precursor = [e for e in events
                             if not e['baseline_results'].get('pragmatic_signal', {}).get('any_pragmatic_before_peak')]

        results['toxicity_precursor'] = {
            'with_precursor': len(with_precursor),
            'without_precursor': len(without_precursor),
            'with_avg_tox': float(np.mean([np.mean([w['toxicity_mean'] for w in e['window_features']])
                                           for e in with_precursor])) if with_precursor else 0,
            'without_avg_tox': float(np.mean([np.mean([w['toxicity_mean'] for w in e['window_features']])
                                              for e in without_precursor])) if without_precursor else 0,
        }

        # 窗口位置分析
        positions = []
        for e in events:
            ps = e['baseline_results'].get('pragmatic_signal', {})
            peak_idx = ps.get('peak_idx', 0)
            n_windows = e['n_windows']
            ratio = peak_idx / max(n_windows, 1)
            positions.append({
                'event': e['event'],
                'peak_ratio': ratio,
                'has_precursor': ps.get('any_pragmatic_before_peak', False),
                'early_peak': ratio < 0.3,
                'late_peak': ratio > 0.7,
            })

        early = [p for p in positions if p['early_peak']]
        late = [p for p in positions if p['late_peak']]
        results['window_position'] = {
            'early_peaks': len(early),
            'late_peaks': len(late),
            'early_precursor_rate': sum(1 for p in early if p['has_precursor']) / max(len(early), 1) * 100,
            'late_precursor_rate': sum(1 for p in late if p['has_precursor']) / max(len(late), 1) * 100,
        }

        return results

    def reflect(self, hypothesis: Dict, results: Dict) -> Dict[str, Any]:
        """阶段5: 反思实验结果"""
        system_prompt = """你是一个科学研究的反思Agent。
评估实验结果是否支持或反驳研究假设。
以JSON格式输出: verdict, evidence, reasoning, new_insight, confidence。"""

        user_prompt = f"""假设: {json.dumps(hypothesis, ensure_ascii=False)}
实验结果: {json.dumps(results, ensure_ascii=False)}
请评估假设是否被实验结果支持。"""

        response = self.call_llm(system_prompt, user_prompt, 2000)

        reflection = {
            'hypothesis': hypothesis.get('hypothesis', ''),
            'verdict': 'inconclusive',
            'evidence': '',
            'reasoning': response[:1000],
        }

        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                reflection['verdict'] = parsed.get('verdict', 'inconclusive')
                reflection['evidence'] = parsed.get('evidence', '')
                reflection['new_insight'] = parsed.get('new_insight', '')
                reflection['confidence'] = parsed.get('confidence', 0.5)
        except Exception:
            pass

        self.research_log['findings'].append(reflection)
        return reflection

    def propose(self, reflections: List[Dict], perception: Dict) -> Dict:
        """阶段6: 提议下一步研究方向"""
        system_prompt = """你是一个研究策略规划Agent。
基于当前研究进展，为操作者提供下一步研究方向的提议。
以JSON格式输出: summary, key_findings, recommendations, open_questions。"""

        findings_text = "\n".join([
            f"  [{r.get('verdict', '?')}] {r.get('hypothesis', '')[:80]}"
            for r in reflections
        ])

        ts = perception['trial_stats']
        user_prompt = f"""研究进展:
{findings_text}

数据: {ts['n_events']}事件, 前兆率{ts['any_precursor']}/{ts['n_events']}
请提议下一步研究方向。"""

        response = self.call_llm(system_prompt, user_prompt, 2500)
        return {'response': response, 'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}

    def run_cycle(self, max_hypotheses: int = 3) -> Dict[str, Any]:
        """运行完整闭环"""
        perception = self.perceive()
        hypotheses = self.hypothesize(perception)[:max_hypotheses]

        reflections = []
        for h in hypotheses:
            results = self.execute_experiment(h, perception)
            reflection = self.reflect(h, results)
            reflections.append(reflection)

        proposal = self.propose(reflections, perception)

        cycle = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'perception': perception,
            'hypotheses': hypotheses,
            'reflections': reflections,
            'proposal': proposal,
        }
        self.research_log['cycles'].append(cycle)
        return cycle


# ==================================================================
# 主入口
# ==================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("网络暴力演化前兆的窗口突变探索 - 代码仓库")
    print("=" * 60)
    print()
    print("模块列表:")
    print("  1. FeatureExtractor      - EPITOME语用特征提取")
    print("  2. BaselineSystems       - 四种基线对比系统")
    print("  3. PipelineRunner        - 30事件流水线执行器")
    print("  4. LLMZeroShotBaseline   - LLM零样本基线(第五基线)")
    print("  5. ResearchAgent         - Agent闭环研究系统")
    print()
    print("使用方法:")
    print("  from cyberbullying_research import FeatureExtractor")
    print("  extractor = FeatureExtractor()")
    print("  features = extractor.extract_all('这条评论有毒')")
    print("  print(features)")
    print()

    # 快速演示
    extractor = FeatureExtractor()
    test_texts = [
        "心疼这个孩子，希望他早日康复",
        "都怪他自己，活该！",
        "呵呵，真棒呢，真是个人才",
        "这种垃圾就该去死",
    ]
    print("特征提取演示:")
    for text in test_texts:
        f = extractor.extract_all(text)
        print(f"  '{text[:20]}...' -> emp={f['empathy']:.1f} blm={f['blame']:.1f} "
              f"sar={f['sarcasm']:.1f} tox={f['toxicity']:.1f}")
