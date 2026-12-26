/* Desktop-only composition. Existing controls, IDs and business handlers are retained. */
(() => {
  'use strict';
  const VERSION = '2026.10.workbench.1';
  if (window.KATWorkbench?.version === VERSION) return {ready: true, version: VERSION};
  const originalNodes = new Map([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
  const $ = id => document.getElementById(id) || originalNodes.get(id);
  const originalWrap = document.querySelector('.wrap');
  const originalHeader = document.querySelector('body > header');
  const navigation = $('sceneNav');
  if (!originalWrap || !navigation || !$('mineDrop')) return {ready: false};
  const moves = [];
  const move = (node, parent) => {
    if (!node) throw new Error('工作台所需控件缺失');
    moves.push([node, node.parentNode, node.nextSibling]); parent.appendChild(node); return node;
  };
  const element = (tag, className, text) => {
    const node = document.createElement(tag); if (className) node.className = className;
    if (text) node.textContent = text; return node;
  };
  const paths = {
    image: '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8" cy="8" r="1.5"/><path d="m3 17 6-6 4 4 3-3 5 5"/>',
    compare: '<rect x="3" y="4" width="7" height="16" rx="2"/><rect x="14" y="4" width="7" height="16" rx="2"/><path d="M11 9h2m-2 6h2"/>',
    agents: '<path d="M8 8h8v8H8zM12 3v5m0 8v5M3 12h5m8 0h5"/><circle cx="12" cy="3" r="1"/><circle cx="12" cy="21" r="1"/><circle cx="3" cy="12" r="1"/><circle cx="21" cy="12" r="1"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v10H3z"/><path d="M3 10h18"/>',
    book: '<path d="M4 4h6a2 2 0 0 1 2 2v15a3 3 0 0 0-3-2H4zm16 0h-6a2 2 0 0 0-2 2v15a3 3 0 0 1 3-2h5z"/>',
    chart: '<path d="M4 3v17h17M8 15l4-5 4 2 5-7"/>',
    upload: '<path d="M12 16V4m-5 5 5-5 5 5M4 15v5h16v-5"/>',
    help: '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 4 2c-1 .7-1.5 1.2-1.5 2.5M12 17h.01"/>',
    arrow: '<path d="M7 17 17 7M7 7h10v10"/>',
    eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    layers: '<path d="m12 3 10 6-10 6L2 9zm-9 11 9 5 9-5M3 18l9 5 9-5"/>',
    clear: '<path d="m5 6 13 13M18 6 5 19"/>',
    pin: '<path d="M20 10c0 6-8 11-8 11S4 16 4 10a8 8 0 1 1 16 0z"/><circle cx="12" cy="10" r="2.5"/>',
    terrain: '<path d="M2 15.5 8.5 5l3 5 3.3-5.5L22 16H6l3-4 1.6 2M3 19h18"/>',
    expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5"/>',
    shrink: '<path d="M9 4v5H4m16 0h-5V4m0 16v-5h5M4 15h5v5"/>',
    crop: '<rect x="4" y="4" width="16" height="16" rx="2" stroke-dasharray="3 3"/><path d="M9 12h6m-3-3v6"/>',
    settings: '<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
    chevron: '<path d="m9 6 6 6-6 6"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.5"/>',
    scan: '<path d="M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3m0 8v3a2 2 0 0 1-2 2h-3m-8 0H5a2 2 0 0 1-2-2v-3M3 12h18"/>',
  };
  const icon = name => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    node.setAttribute('viewBox', '0 0 24 24'); node.setAttribute('fill', 'none');
    node.setAttribute('stroke', 'currentColor'); node.setAttribute('stroke-width', '1.7');
    node.setAttribute('stroke-linecap', 'round'); node.setAttribute('stroke-linejoin', 'round');
    node.setAttribute('aria-hidden', 'true'); node.innerHTML = paths[name] || paths.image; return node;
  };
  const button = (label, action, name, className = '') => {
    const node = element('button', `desk-button ${className}`); node.type = 'button';
    node.setAttribute('aria-label', label); node.title = label;
    if (name) node.append(icon(name)); node.append(element('span', '', label));
    node.addEventListener('click', action); return node;
  };
  const scenes = {
    'scene-mine': ['影像检测', '导入矿区影像，圈定范围，查看检测结果与复核报告。', 'image'],
    'scene-compare': ['变化分析', '对比同一范围的两期影像，检查模型候选的变化。', 'compare'],
    'scene-qa': ['智能体问答', '围绕一张影像提问，查看实际执行角色与分析依据。', 'agents'],
    'scene-archive': ['案例归档', '按矿区整理分析记录，回看影像并保存复核意见。', 'folder'],
    'scene-kb': ['安全知识库', '查找规范、处置措施与公开案例，核对资料出处。', 'book'],
    'scene-bench': ['模型评测', '在LMHLD测试图块上查看区域模型与多尺度结果。', 'chart'],
  };

  // Decorative contour lines belong only to the empty view and the navigation rail.
  function contours() {
    const art = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    art.setAttribute('viewBox', '0 0 900 620');
    art.setAttribute('preserveAspectRatio', 'xMidYMid slice');
    art.setAttribute('aria-hidden', 'true');
    art.classList.add('desk-contours');
    for (let i = 0; i < 25; i++) {
      const line = document.createElementNS(art.namespaceURI, 'path');
      const spread = i * 11;
      line.setAttribute('d', `M${5 + spread} -30 C${20 + spread} 95
        ${-128 + spread * .8} 142 ${-30 + spread * .83} 273
        S${-32 + spread} 467 ${-260 + spread} 575
        M${960 - spread} 665 C${1030 - spread * 1.38} 501
        ${801 - spread * .92} 446 ${911 - spread * .86} 293
        S${879 - spread * .9} 108 ${1030 - spread} -60`);
      line.setAttribute('stroke-width', i % 5 === 0 ? '1.4' : '.8');
      art.append(line);
    }
    return art;
  }

  try {
    const root = element('div', 'desk-shell'); root.id = 'katWorkbench';
    const sidebar = element('aside', 'desk-sidebar');
    const brand = element('div', 'desk-brand');
    const mark = element('span', 'desk-brand-mark'); mark.append(icon('terrain'));
    const brandText = element('div'); brandText.append(element('strong', '', '矿安天眼'), element('small', '', '矿区影像分析工作台'));
    brand.append(mark, brandText); sidebar.append(brand);
    sidebar.append(element('div', 'desk-nav-heading', '监测工作区')); move(navigation, sidebar);
    const pills = [...navigation.querySelectorAll('.nav-pill')];
    Object.entries(scenes).forEach(([id, [title, , symbol]], index) => {
      const pill = pills.find(node => node.dataset.target === id);
      if (!pill) throw new Error('工作区导航缺失');
      if (index === 4) navigation.append(element('div', 'desk-nav-heading', '研究与资料'));
      pill.replaceChildren(icon(symbol), element('span', 'desk-nav-label', title));
      pill.setAttribute('aria-label', title);
      pill.title = title;
      pill.setAttribute('role', 'button'); pill.tabIndex = 0; navigation.append(pill);
    });
    const sidebarFoot = element('div', 'desk-sidebar-foot');
    sidebar.append(contours(), sidebarFoot);

    const workspace = element('main', 'desk-workspace');
    const topbar = element('div', 'desk-topbar');
    const heading = element('div', 'desk-heading');
    const titleLine = element('div', 'desk-title-line');
    const title = element('h1', 'desk-page-title'); const badges = element('div', 'desk-scene-badges');
    titleLine.append(title, badges); const subtitle = element('p', 'desk-page-subtitle'); heading.append(titleLine, subtitle);
    topbar.append(heading);
    const utilities = element('div', 'desk-utilities');
    move(originalHeader.querySelector('.status-dot'), utilities);
    const help = button('操作指引', () => helpDialog.showModal(), 'help', 'desk-help');
    sidebarFoot.append(help, button('打开网页版', () => window.open(location.origin + '/', '_blank'), 'arrow', 'desk-web-link'));
    const context = button('选择归档案例', () => selectScene('scene-archive'), 'folder', 'desk-context');
    const caseLabel = $('activeCaseLabel');
    caseLabel.textContent = '选择归档案例';
    context.querySelector('span').remove();
    move(caseLabel, context);
    context.append(icon('chevron'));
    const caseWatch = new MutationObserver(() => {
      context.title = caseLabel.textContent;
      context.setAttribute('aria-label', caseLabel.textContent);
    });
    caseWatch.observe(caseLabel, {childList: true, characterData: true, subtree: true});
    utilities.append(context); topbar.append(utilities);
    const stage = element('div', 'desk-stage');
    Object.keys(scenes).forEach(id => {
      const scene = $(id); const badge = scene.querySelector('.scene-badge');
      if (badge) { badge.dataset.scene = id; move(badge, badges); }
      move(scene, stage); scene.classList.add('desk-scene');
    });
    workspace.append(topbar, stage);
    const footer = element('div', 'desk-statusbar');
    footer.append(element('span', '', '影像结果用于辅助筛查与人工复核'), element('span', '', '本地工作区   /   导出至 D 盘'));
    workspace.append(footer); root.append(sidebar, workspace);
    document.body.append(root);
    const helpDialog = element('dialog', 'desk-help-dialog');
    helpDialog.innerHTML = '<div class="desk-help-kicker">开始一次分析</div><h2>从影像到可复核的结果</h2><ol><li><b>导入影像</b><p>选择或拖入矿区影像。GeoTIFF会读取原始波段与地理标签。</p></li><li><b>设置并检测</b><p>可在原图拖动圈定范围，再点击“开始检测”。通常保留默认模型即可。</p></li><li><b>查看结果与报告</b><p>切换原图和候选叠加，查看量测与分级依据，再生成复核报告。</p></li><li><b>保存与交接</b><p>在案例归档中补充意见；导出文件保存在D盘导出目录。</p></li></ol>';
    helpDialog.append(button('知道了', () => helpDialog.close(), null, 'desk-primary'));
    root.append(helpDialog);

    let current = 'scene-mine';
    function syncNavigation() {
      pills.forEach(pill => { const active = pill.dataset.target === current; pill.classList.toggle('active', active); pill.setAttribute('aria-current', active ? 'page' : 'false'); });
      navigation.scrollLeft = 0;
    }
    function selectScene(id) {
      if (!scenes[id]) return;
      current = id; root.dataset.scene = id;
      Object.keys(scenes).forEach(key => { $(key).hidden = key !== id; $(key).style.display = key === id ? 'block' : 'none'; });
      badges.querySelectorAll('[data-scene]').forEach(node => { node.hidden = node.dataset.scene !== id; });
      title.textContent = scenes[id][0]; subtitle.textContent = scenes[id][1]; syncNavigation();
      if (id === 'scene-archive') loadArchiveCases();
      requestAnimationFrame(() => { fitCanvas(); syncNavigation(); });
    }
    navigation.addEventListener('click', event => {
      if (!window.KATWorkbench) return;
      const pill = event.target.closest('.nav-pill'); if (!pill) return;
      event.preventDefault(); event.stopImmediatePropagation(); selectScene(pill.dataset.target);
    }, true);
    navigation.addEventListener('keydown', event => {
      if (!window.KATWorkbench) return;
      if ((event.key === 'Enter' || event.key === ' ') && event.target.matches('.nav-pill')) { event.preventDefault(); selectScene(event.target.dataset.target); }
    });
    window.addEventListener('resize', () => requestAnimationFrame(syncNavigation));
    window.addEventListener('scroll', () => requestAnimationFrame(syncNavigation), {passive: true});

    function panel(label, subtitleText) {
      const node = element('section', 'desk-panel'); const head = element('div', 'desk-panel-head');
      head.append(element('h2', '', label)); if (subtitleText) head.append(element('span', 'desk-muted', subtitleText));
      node.append(head); return node;
    }
    function inspector(labels) {
      const node = element('aside', 'desk-inspector'); const tabs = element('div', 'desk-tabs'); tabs.setAttribute('role', 'tablist');
      const panes = labels.map((label, index) => {
        const pane = element('div', 'desk-tab-panel'); pane.setAttribute('role', 'tabpanel'); pane.hidden = index !== 0;
        const tab = button(label, () => select(index)); tab.setAttribute('role', 'tab'); tab.setAttribute('aria-selected', String(index === 0));
        tabs.append(tab); node.append(pane); return pane;
      });
      node.prepend(tabs);
      function select(index) {
        panes.forEach((pane, i) => { pane.hidden = i !== index; });
        [...tabs.children].forEach((tab, i) => tab.setAttribute('aria-selected', String(i === index)));
        node.dataset.tab = String(index);
      }
      return {node, panes, select};
    }
    function empty(label, description, symbol = 'layers') {
      const node = element('div', 'desk-empty'); node.append(icon(symbol), element('h3', '', label), element('p', '', description)); return node;
    }
    function makeAdvanced(titleText) {
      const detail = element('details', 'desk-advanced'); detail.append(element('summary', '', titleText)); return detail;
    }
    const mine = $('scene-mine').querySelector('.scene-body');
    const originalColumns = mine.querySelector(':scope > .cols');
    const settings = originalColumns.children[1];
    const bandNote = mine.querySelector(':scope > .note');
    const roi = $('roiWrap'); const roiColumns = roi.querySelector('.cols'); const roiExplanation = roiColumns.children[1];
    const layout = element('div', 'desk-analysis-layout');
    const center = element('div', 'desk-analysis-main');
    const viewer = panel('影像视图'); viewer.classList.add('desk-viewer');
    viewer.querySelector('h2').prepend(icon('image'));
    const tools = element('div', 'desk-viewer-tools');
    const originalButton = button('原始影像', () => setImageMode('original'), 'eye'); originalButton.id = 'deskOriginalView';
    const overlayButton = button('检测叠加', () => setImageMode('overlay'), 'layers'); overlayButton.id = 'deskOverlayView'; overlayButton.disabled = true;
    const imageModes = element('div', 'desk-view-modes'); imageModes.append(originalButton, overlayButton);
    const chooseImage = button('更换影像', () => $('mineFile').click(), 'upload');
    const expand = button('放大视图', () => focusView(!layout.classList.contains('desk-focused')), 'expand', 'desk-expand');
    function focusView(enabled) {
      layout.classList.toggle('desk-focused', enabled);
      expand.setAttribute('aria-pressed', String(enabled));
      const label = enabled ? '退出放大' : '放大视图';
      expand.title = label;
      expand.setAttribute('aria-label', label);
      expand.replaceChildren(icon(enabled ? 'shrink' : 'expand'), element('span', '', label));
    }
    window.addEventListener('keydown', event => {
      if (current === 'scene-mine' && !helpDialog.open && event.key === 'Escape') focusView(false);
    });
    tools.append(imageModes, chooseImage, expand);
    viewer.querySelector('.desk-panel-head').append(tools);
    const canvasArea = element('div', 'desk-canvas-area'); canvasArea.id = 'deskCanvasArea';
    canvasArea.append(contours());
    move($('mineDrop'), canvasArea); move(roi, canvasArea);
    const art = $('mineDrop').querySelector('.di');
    art.classList.add('desk-terrain');
    art.setAttribute('aria-hidden', 'true');
    art.replaceChildren();
    $('mineDrop').querySelector('.dt').textContent = '将矿区影像拖到这里';
    $('mineDrop').querySelector('.dh').textContent = '支持 GeoTIFF、JPG 和 PNG 格式';
    const pick = element('span', 'desk-choose-file');
    pick.append(icon('upload'),element('span', '', '选择影像'));
    $('mineDrop').querySelector('.d-empty').append(pick);
    $('mineFile').setAttribute('aria-label', '选择矿区影像，支持JPG、PNG和GeoTIFF');
    const overlay = element('img', 'desk-overlay-image'); overlay.alt = '同次检测候选叠加'; overlay.hidden = true; canvasArea.append(overlay);
    const waiting = element('div', 'desk-image-loading', '正在读取影像…'); waiting.hidden = true; canvasArea.append(waiting);
    waiting.setAttribute('role', 'status');
    let failedPreview = null;
    $('mineThumb').addEventListener('error', () => {
      if (mineFileObj && !isTiffFile(mineFileObj) && !roiImg) {
        failedPreview = mineFileObj;
        queueSync();
      }
    });
    const canvasFooter = element('div', 'desk-canvas-footer');
    const rangeText = element('span', 'desk-range-text', '导入影像后，可直接在图上拖动圈定范围');
    const clearSelection = button('清除范围', () => { clearRoi(); setImageMode('original'); }, 'clear');
    canvasFooter.append(icon('crop'), rangeText, clearSelection);
    const metadata = element('div', 'desk-image-metadata');
    viewer.append(canvasArea, canvasFooter, metadata); center.append(viewer);
    const right = inspector(['分析设置', '检测结果', '复核报告']); right.node.id = 'deskMineInspector';
    const [settingsPane, resultsPane, reportPane] = right.panes;
    const parameters = element('h2', 'desk-inspector-title', '检测参数');
    parameters.prepend(icon('settings'));
    settingsPane.append(parameters);
    const fields = [...settings.querySelectorAll(':scope > .field')];
    move(fields[0], settingsPane); move(fields[1], settingsPane);
    fields[0].querySelector('.hint').textContent = 'RGB 影像可选择联合适配模型进行对照。';
    const gridHint = fields[1].querySelector('.hint');
    const advanced = makeAdvanced('波段与分辨率');
    move(bandNote, advanced); move(fields[2], advanced); settingsPane.append(advanced);
    const rangeHelp = makeAdvanced('监测范围');
    const scopeValue = element('span', 'desk-scope-value');
    rangeHelp.querySelector('summary').append(scopeValue);
    move(roiExplanation, rangeHelp); settingsPane.append(rangeHelp);
    const guide = element('div', 'desk-guidance');
    guide.append(icon('info'), element('span', '', '导入后可在原图上拖动圈选范围。'));
    settingsPane.append(guide);
    const resultEmpty = empty('尚无检测结果', '完成检测后，在这里查看候选占比、对象量测与筛查依据。');
    resultsPane.append(resultEmpty); move($('uploadResult'), resultsPane);
    const reportEmpty = empty('等待生成复核报告', '先完成检测，再从检测结果中生成报告。协作过程与知识出处会保留。', 'agents');
    reportPane.append(reportEmpty); move($('rp-upload'), reportPane);
    const action = element('div', 'desk-primary-action'); move($('uploadBtn'), action);
    $('uploadBtn').prepend(icon('scan'));
    right.node.append(action);
    layout.append(center, right.node); mine.append(layout); originalColumns.hidden = true;
    originalColumns.classList.add('desk-original-columns');
    let imageMode = 'original', overlaySource = '', priorStats = null, priorFile = null;
    function setImageMode(mode) {
      imageMode = mode === 'overlay' && overlaySource ? 'overlay' : 'original';
      canvasArea.dataset.view = imageMode; overlay.hidden = imageMode !== 'overlay';
      originalButton.classList.toggle('active', imageMode === 'original'); overlayButton.classList.toggle('active', imageMode === 'overlay');
      originalButton.setAttribute('aria-pressed', String(imageMode === 'original'));
      overlayButton.setAttribute('aria-pressed', String(imageMode === 'overlay'));
      updateRangeHint();
      if (imageMode === 'original') requestAnimationFrame(fitCanvas);
    }
    function fitCanvas() {
      if (!window.KATWorkbench || current !== 'scene-mine' || !roiImg || imageMode !== 'original') return;
      const canvas = $('roiCanvas'), bounds = canvasArea.getBoundingClientRect();
      const scale = Math.min((bounds.width - 40) / roiImg.width, (bounds.height - 40) / roiImg.height);
      if (!Number.isFinite(scale) || scale <= 0) return;
      const width = Math.max(1, Math.round(roiImg.width * scale)), height = Math.max(1, Math.round(roiImg.height * scale));
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; drawRoi(); }
      if (canvas.style.width !== `${width}px`) canvas.style.width = `${width}px`;
      if (canvas.style.height !== `${height}px`) canvas.style.height = `${height}px`;
    }
    canvasArea.addEventListener('dragover', event => { event.preventDefault(); canvasArea.classList.add('dragover'); });
    canvasArea.addEventListener('dragleave', () => canvasArea.classList.remove('dragover'));
    canvasArea.addEventListener('drop', event => {
      if (event.target.closest('#mineDrop')) return;
      event.preventDefault(); canvasArea.classList.remove('dragover');
      if (event.dataTransfer?.files[0]) handleMineFile(event.dataTransfer.files[0]);
    });
    $('uploadBtn').addEventListener('click', () => { if (mineFileObj) right.select(1); });

    // Comparison: inputs/controls remain together, output is a separate canvas card.
    const comparison = $('scene-compare').querySelector('.scene-body');
    const compareColumns = comparison.querySelector(':scope > .cols');
    const compareOptions = comparison.querySelector(':scope > .note');
    const compareLayout = element('div', 'desk-analysis-layout desk-compare-layout');
    const compareMain = element('div', 'desk-compare-main');
    const pairPanel = panel('两期影像', '选择相同范围的前后两期影像'); move(compareColumns, pairPanel);
    pairPanel.querySelector('h2').prepend(icon('compare'));
    ['cmpT1', 'cmpT2'].forEach((id, index) => {
      const input = $(id), preview = $(id + 'Prev'), column = input.parentElement;
      const tag = column.querySelector('.step-tag');
      tag.replaceChildren(element('b', '', index ? 'T2' : 'T1'), element('span', '', index ? '后期影像' : '前期影像'));
      const picker = element('label', 'desk-pair-picker');
      const caption = element('span', 'desk-pair-name');
      const prompt = element('span', 'desk-pair-prompt');
      prompt.append(icon('upload'), element('span', '', '选择影像'));
      picker.htmlFor = id;
      picker.append(prompt); column.append(picker, caption);
      move(input, picker); move(preview, picker);
      input.setAttribute('aria-label', index ? '选择后期影像 T2' : '选择前期影像 T1');
      input.addEventListener('change', () => {
        const file = input.files[0];
        picker.classList.toggle('has-file', Boolean(file));
        caption.textContent = file?.name || '';
        caption.title = caption.textContent;
        if (!file || isTiffFile(file)) preview.style.display = 'none';
      });
    });
    const changePanel = panel('变化结果', '仅在共同有效范围内比较');
    changePanel.querySelector('h2').prepend(icon('layers'));
    const changeEmpty = empty('准备对比两期影像', '选择同一区域的两期影像，检查位置对应方式，再运行变化分析。', 'compare');
    changePanel.append(changeEmpty); move($('cmpResult'), changePanel); compareMain.append(pairPanel, changePanel);
    const compareRight = inspector(['分析设置', '复核报告']);
    const comparisonSettings = element('h2', 'desk-inspector-title', '对比参数');
    comparisonSettings.prepend(icon('settings'));
    compareRight.panes[0].append(comparisonSettings); move(compareOptions, compareRight.panes[0]);
    move($('cmpReportBtn'), compareRight.panes[0]);
    const compareGuide = element('div', 'desk-guidance');
    compareGuide.append(icon('info'), element('span', '', '请结合原图与作业记录核查变化。'));
    compareRight.panes[0].append(compareGuide);
    const compareReportEmpty = empty('等待变化趋势报告', '完成变化分析后，可以生成同次报告并导出交接。', 'agents');
    compareRight.panes[1].append(compareReportEmpty); move($('rp-compare'), compareRight.panes[1]);
    const compareAction = element('div', 'desk-primary-action'); move($('cmpBtn'), compareAction); compareRight.node.append(compareAction);
    $('cmpBtn').prepend(icon('compare'));
    compareLayout.append(compareMain, compareRight.node); comparison.append(compareLayout);

    // Use the existing overlay and bounds so the desktop view shares the original pixel grid.
    function arrangeComparison() {
      const results = $('cmpResult');
      const first = results.firstElementChild;
      if (!first || first.dataset.arranged) return;
      first.dataset.arranged = 'true';
      const overview = results.querySelector(':scope > figure');
      if (overview) {
        const caption = overview.querySelector('figcaption');
        const coordinates = caption ? [...caption.childNodes].filter(node =>
          node.nodeType === Node.TEXT_NODE && node.textContent.trim()) : [];
        if (coordinates.length > 1) {
          const [title, ...locations] = coordinates;
          const disclosure = makeAdvanced('复测窗口与候选坐标');
          for (const item of locations) disclosure.append(element('div', '', item.textContent));
          caption.replaceChildren(title, disclosure);
        }
        const local = overview.nextElementSibling;
        if (local?.querySelector('.cols figure')) {
          const views = element('div', 'desk-change-views');
          overview.before(views);
          views.append(overview, local);
        }
      }
      if (first.matches('.note') && first.querySelector('strong')) {
        for (const label of results.querySelectorAll('.note > strong, .note > div:not(.cols)')) {
          if (label.childElementCount) continue;
          const value = label.textContent.replace(/primary_t2/g, '主影像 T2')
            .replace(/backup_t2_(\d+)/g, '备选 T2（$1）').replace(/roi_(\d+)/g, '区域 $1');
          if (value !== label.textContent) label.textContent = value;
        }
      }
      if (current === 'scene-compare' && (overview || first.matches('.cols-3'))) {
        compareMain.scrollTop = changePanel.offsetTop - pairPanel.offsetTop;
      }
    }
    const comparisonWatch = new MutationObserver(arrangeComparison);
    comparisonWatch.observe($('cmpResult'), {childList: true});

    ['scene-kb', 'scene-archive'].forEach(id => $(id).querySelector('.scene-body').classList.add('desk-document-page'));
    const qaGrid = $('scene-qa').querySelector('.cols');
    qaGrid.classList.add('desk-qa-grid');
    const [qaInput, qaOutput] = qaGrid.children;
    for (const [column, name, symbol] of [[qaInput, '影像与问题', 'image'], [qaOutput, '协作分析结果', 'agents']]) {
      const heading = column.querySelector('.step-tag');
      heading.replaceChildren(icon(symbol), element('span', '', name));
    }
    move($('qaRunBtn'), qaInput);
    move($('qaMock'), qaOutput);
    move($('qaFinal'), qaOutput);
    $('qaDrop').querySelector('.di').replaceChildren(icon('image'));
    $('qaPanel').querySelector('.empty .ei').replaceChildren(icon('agents'));
    $('qaPanel').querySelector('.empty > div[style]')?.remove();
    const benchmark = $('scene-bench').querySelector('.scene-body');
    const benchControls = panel('评测设置');
    const benchResults = panel('测试样本');
    benchControls.querySelector('h2').prepend(icon('settings'));
    benchResults.querySelector('h2').prepend(icon('chart'));
    const benchForm = element('div', 'desk-bench-form');
    benchControls.append(benchForm);
    const regionHeading = benchmark.querySelector('.step-tag');
    regionHeading.textContent = '测试区域';
    move(regionHeading, benchForm);
    move($('regionChips'), benchForm);
    for (const field of benchmark.querySelectorAll('.checkline')) move(field, benchForm);
    const benchAction = element('div', 'desk-primary-action');
    move($('detectBtn'), benchAction);
    benchControls.append(benchAction);
    const sampleEmpty = empty('等待运行评测', '选择测试区域并开始检测，点击样本可查看详情和生成复核报告。', 'chart');
    benchResults.append(sampleEmpty);
    const sampleList = element('div', 'desk-bench-samples');
    for (const id of ['sampleGrid', 'pipelineBtn', 'rp-dataset']) move($(id), sampleList);
    benchResults.append(sampleList);
    const benchLayout = element('div', 'desk-analysis-layout desk-bench-layout');
    benchLayout.append(benchResults, benchControls);
    benchmark.append(benchLayout);
    document.querySelectorAll('#regionChips .region-chip').forEach(chip => {
      chip.textContent = chip.textContent.replace(/^[\p{Regional_Indicator}\s]+/u, '');
      chip.setAttribute('role', 'button');
      chip.tabIndex = 0;
      chip.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); chip.click(); }
      });
    });
    const kbPrompt = element('div', 'desk-kb-prompt');
    kbPrompt.append(icon('book'), element('h2', '', '安全知识检索'));
    const kbBody = $('scene-kb').querySelector('.scene-body');
    kbBody.prepend(kbPrompt);
    const examples = element('div', 'desk-kb-topics');
    for (const topic of ['边坡监测', '排土场', '预警处置', '滑坡案例']) {
      examples.append(button(topic, () => { $('kbQuery').value = topic; $('kbQuery').focus(); }));
    }
    $('kbResults').before(examples);
    $('kbQuery').addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.isComposing) $('kbBtn').click();
    });

    const archiveLayout = $('scene-archive').querySelector('.archive-layout');
    const archiveWorkspace = archiveLayout.querySelector('.archive-workspace');
    const archiveTabs = inspector(['记录与影像', '分析报告', '人工复核']);
    archiveTabs.node.classList.add('desk-archive-tabs');
    move(archiveWorkspace, archiveTabs.panes[0]);
    const archivedReportEmpty = empty('选择一次历史分析', '在案例中打开一条分析记录，查看同次报告与来源。', 'folder');
    archiveTabs.panes[1].append(archivedReportEmpty); move($('rp-archive'), archiveTabs.panes[1]);
    const reviewEmpty = empty('等待选择复核记录', '打开历史分析后，可以补记核查位置并保存人工意见。', 'pin');
    archiveTabs.panes[2].append(reviewEmpty); move($('archiveReviewPanel'), archiveTabs.panes[2]);
    archiveLayout.append(archiveTabs.node);
    let priorCase = null, priorArchivedReport = null;
    function syncArchive() {
      const selected = archiveReport?.report_id;
      archivedReportEmpty.hidden = Boolean(selected); reviewEmpty.hidden = Boolean(selected);
      if (activeCaseId !== priorCase) {
        priorCase = activeCaseId;
        if (activeCaseId) archiveWorkspace.querySelector('.archive-editor').open = false;
        archiveTabs.select(0);
      }
      if (selected !== priorArchivedReport) { priorArchivedReport = selected; archiveTabs.select(selected ? 2 : 0); }
    }
    const archiveWatch = new MutationObserver(() => queueMicrotask(syncArchive));
    archiveWatch.observe($('archiveReports'), {childList: true, subtree: true});
    archiveWatch.observe($('archiveReviewPanel'), {attributes: true, attributeFilter: ['style']});

    function organizeDetectionResult(stats) {
      const info = $('uploadResult').querySelector('.rc-info');
      if (!info || info.dataset.workbenchOrganized) return;
      info.dataset.workbenchOrganized = 'true';
      const resultTitle = info.querySelector('.rc-title');
      const metrics = element('dl', 'desk-metrics');
      const ratio = stats.area_ratio_available !== false && Number.isFinite(stats.area_ratio)
        ? (stats.area_ratio * 100).toFixed(1) + '%' : '不可计算';
      const count = stats.num_regions_total ?? stats.num_regions;
      for (const [label, value] of [['候选区域', count + ' 处'], ['掩膜占比', ratio],
        ['最大区域', stats.max_region_area + ' 像元']]) {
        const metric = element('div');
        metric.append(element('dt', '', label), element('dd', '', value));
        metrics.append(metric);
      }
      // Keep the web page's notes, supplementary geometry and actions bound to this result.
      for (const node of [...info.childNodes]) {
        if (node.nodeType === Node.TEXT_NODE || node.matches?.('.num, b, br')) node.remove();
      }
      resultTitle.after(metrics);
      if (count !== stats.num_regions) metrics.after(element('div', 'desk-result-scope', `列出其中 ${stats.num_regions} 处候选区域`));
      info.prepend(element('div', 'desk-result-scope', stats.scope === 'roi' ? '当前圈定监测范围' : '整幅影像范围'));
      const notes = [...info.querySelectorAll(':scope > .note')];
      const disclosure = makeAdvanced('影像条件与适用范围'); disclosure.classList.add('desk-result-notes');
      notes.filter(note => !note.matches('.roi, .err, .warn')).forEach(note => disclosure.append(note));
      if (disclosure.children.length > 1) info.append(disclosure);
      const foot = $('uploadResult').querySelector('.rc-foot');
      if (foot) {
        const label = foot.querySelector('.btn-text'); if (label) label.textContent = '生成复核报告';
        info.insertBefore(foot, info.querySelector(':scope > details'));
      }
    }

    const stripEmoji = node => {
      if (!node) return;
      node.querySelectorAll('.btn-text,.pr-label,.kb-title,.step-title').forEach(label => {
        for (const child of label.childNodes) if (child.nodeType === Node.TEXT_NODE) {
          const next = child.textContent.replace(/^[\s\p{Extended_Pictographic}\uFE0F\u200D]+/u, '');
          if (next !== child.textContent) child.textContent = next;
        }
      });
    };
    let queued = false;
    function updateRangeHint() {
      const share = roiFrac ? ((roiFrac.x1 - roiFrac.x0) * (roiFrac.y1 - roiFrac.y0) * 100).toFixed(1) : null;
      rangeText.textContent = imageMode === 'overlay' ? '红色为模型候选，切换到原始影像可调整范围' :
        roiFrac ? `已圈定图幅的 ${share}%` : '拖动影像圈选范围，默认检测整幅影像';
      scopeValue.textContent = roiFrac ? `已圈定 ${share}%` : '整幅影像';
      clearSelection.hidden = !roiFrac;
    }
    function sync() {
      queued = false;
      const loaded = Boolean(roiImg && mineFileObj), stats = lastGeomStats;
      if (stats) organizeDetectionResult(stats);
      canvasArea.classList.toggle('has-image', loaded);
      const rasterError = $('gsdStatus').textContent.startsWith('栅格读取失败');
      const readFailed = rasterError || Boolean(mineFileObj && failedPreview === mineFileObj && !loaded);
      waiting.hidden = !mineFileObj || loaded;
      waiting.textContent = rasterError ? $('gsdStatus').textContent :
        readFailed ? '无法读取这张影像，请点击上方的“更换影像”重新选择。' : '正在读取影像…';
      waiting.classList.toggle('desk-preview-error', readFailed);
      imageModes.hidden = !loaded;
      canvasFooter.hidden = !loaded;
      gridHint.hidden = $('uploadGrid').value === 'native';
      updateRangeHint();
      const file = mineFileObj;
      chooseImage.hidden = !file;
      const geo = lastMeta?.georeference;
      const dimensions = geo || roiImg;
      const fileMeta = file ? [file.name, `${(file.size / 1024 / 1024).toFixed(2)} MB`, dimensions ? `${dimensions.width} × ${dimensions.height} px` : '', currentGsd() ? `${currentGsd()} 米/像素` : '分辨率待确认'].filter(Boolean) : [];
      const metaText = fileMeta.join('   ·   ');
      metadata.hidden = !file;
      if (metadata.textContent !== metaText) { metadata.textContent = metaText; metadata.title = metaText; }
      if (!$('uploadBtn').classList.contains('running')) {
        $('uploadBtn').disabled = !loaded || readFailed;
        const label = $('uploadBtn').querySelector('.btn-text');
        const caption = stats ? '重新检测' : '开始检测';
        if (label.textContent !== caption) label.textContent = caption;
      }
      action.classList.toggle('desk-repeat', Boolean(stats));
      resultEmpty.hidden = Boolean($('uploadResult').textContent.trim());
      const resultImage = $('uploadResult').querySelector('.rc-main > img');
      const nextOverlay = stats && resultImage ? resultImage.src : '';
      if (nextOverlay !== overlaySource) {
        overlaySource = nextOverlay;
        if (overlaySource) { overlay.src = overlaySource; right.select(1); setImageMode('overlay'); }
        else { overlay.removeAttribute('src'); setImageMode('original'); }
      }
      overlayButton.disabled = !overlaySource;
      if (priorStats && !stats && !$('uploadBtn').classList.contains('running')) right.select(0);
      if (file !== priorFile) {
        priorFile = file;
        setImageMode('original');
        if (file) right.select(0);
      }
      priorStats = stats;
      const hasReport = $('rp-upload').classList.contains('show'); reportEmpty.hidden = hasReport;
      const compareHasReport = $('rp-compare').classList.contains('show'); compareReportEmpty.hidden = compareHasReport;
      changeEmpty.hidden = Boolean($('cmpResult').textContent.trim());
      sampleEmpty.hidden = Boolean($('sampleGrid').childElementCount);
      sampleList.hidden = !sampleEmpty.hidden;
      stripEmoji(root); fitCanvas();
    }
    function queueSync() { if (!queued) { queued = true; queueMicrotask(sync); } }
    const watch = new MutationObserver(queueSync);
    ['mineDrop', 'mineThumb', 'mineName', 'gsdStatus', 'roiWrap', 'uploadResult', 'rp-upload', 'cmpResult', 'rp-compare', 'sampleGrid', 'qaPanel', 'kbResults'].forEach(id => watch.observe($(id), {childList: true, subtree: true, attributes: true, characterData: true}));
    const reportObserver = new MutationObserver(() => { if ($('rp-upload').classList.contains('show')) right.select(2); queueSync(); });
    reportObserver.observe($('rp-upload'), {attributes: true, attributeFilter: ['class']});
    const compareObserver = new MutationObserver(() => { if ($('rp-compare').classList.contains('show')) compareRight.select(1); queueSync(); });
    compareObserver.observe($('rp-compare'), {attributes: true, attributeFilter: ['class']});
    new ResizeObserver(() => requestAnimationFrame(fitCanvas)).observe(canvasArea);
    ['mineFile', 'uploadModel', 'uploadGrid', 'gsdInput', 'uploadBands'].forEach(id => { $(id).addEventListener('change', queueSync); $(id).addEventListener('input', queueSync); });
    originalHeader.hidden = true; originalWrap.hidden = true;
    document.body.classList.add('kat-workbench');
    window.KATWorkbench = {version: VERSION, selectScene, refresh: queueSync, currentScene: () => current, setImageMode};
    selectScene(current); sync(); syncArchive();
    return {ready: true, version: VERSION, scenes: Object.keys(scenes).length};
  } catch (error) {
    for (const [node, parent, next] of moves.reverse()) if (parent) parent.insertBefore(node, next?.parentNode === parent ? next : null);
    document.getElementById('katWorkbench')?.remove();
    originalHeader.hidden = false; originalWrap.hidden = false; document.body.classList.remove('kat-workbench');
    throw error;
  }
})();
