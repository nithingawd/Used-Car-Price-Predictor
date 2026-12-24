(() => {
  if (window.carPriceMotion) return;
  window.carPriceMotion = true;

  const navSelector = '[data-testid="stTopNav"]';
  const linkSelector = '[data-testid="stTopNavLink"]';
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const galleryIntervalMs = 3000;
  let scheduled = false;
  let currentGallery;
  let estimateFlow;
  let estimatePath;

  function positionTab() {
    const nav = document.querySelector(navSelector);
    if (!nav) return;
    const current = nav.querySelector(linkSelector + '[aria-current="page"]');
    const parentPath = document.querySelector('[data-nav-parent]')?.dataset.navParent;
    const parent = !current && parentPath
      ? [...nav.querySelectorAll(linkSelector)].find(item => item.pathname.endsWith('/' + parentPath))
      : null;
    const previousParent = nav.querySelector('[data-section-current]');
    if (previousParent !== parent) {
      previousParent?.removeAttribute('data-section-current');
      parent?.setAttribute('data-section-current', '');
    }
    const link = nav.querySelector(linkSelector + ':hover')
      || nav.querySelector(linkSelector + ':focus-visible')
      || current || parent;
    if (!link) {
      delete nav.dataset.slideReady;
      return;
    }
    const track = nav.getBoundingClientRect();
    const tab = link.getBoundingClientRect();
    nav.style.setProperty('--cp-tab-x', (tab.left - track.left - nav.clientLeft) + 'px');
    nav.style.setProperty('--cp-tab-y', (tab.top - track.top - nav.clientTop) + 'px');
    nav.style.setProperty('--cp-tab-width', tab.width + 'px');
    nav.style.setProperty('--cp-tab-height', tab.height + 'px');
    nav.dataset.slideReady = '';
  }

  function mountGallery(gallery) {
    if (currentGallery) currentGallery.stop();
    currentGallery = undefined;
    if (!gallery) return;

    const slides = [...gallery.querySelectorAll('figure')];
    let index = 0;
    let timer;

    function showNext() {
      slides[index].hidden = true;
      index = (index + 1) % slides.length;
      slides[index].hidden = false;
    }

    function resetTimer() {
      clearInterval(timer);
      if (!motion.matches && !document.hidden) {
        timer = setInterval(showNext, galleryIntervalMs);
      }
    }

    motion.addEventListener('change', resetTimer);
    document.addEventListener('visibilitychange', resetTimer);
    currentGallery = {
      gallery,
      stop() {
        clearInterval(timer);
        motion.removeEventListener('change', resetTimer);
        document.removeEventListener('visibilitychange', resetTimer);
      },
    };
    resetTimer();
  }

  function updateEstimate() {
    const target = document.querySelector('[data-estimate-inr]');
    if (!target || !customElements.get('number-flow')) return;
    if (!estimateFlow || estimatePath !== location.pathname) {
      estimateFlow = document.createElement('number-flow');
      estimateFlow.locales = 'en-IN';
      estimateFlow.numberPrefix = '₹ ';
      estimatePath = location.pathname;
    }

    // Streamlit replaces the result markup on reruns, so keep the rolling digits.
    if (estimateFlow.parentElement !== target) target.replaceChildren(estimateFlow);
    const price = Number(target.dataset.estimateInr);
    if (estimateFlow.value !== price) estimateFlow.update(price);
  }

  function positionSegments() {
    for (const track of document.querySelectorAll('.st-key-card-inputs [role="radiogroup"]')) {
      const selected = track.querySelector('button[aria-checked="true"]');
      if (!selected) continue;
      track.style.setProperty('--cp-segment-x', selected.offsetLeft + 'px');
      track.style.setProperty('--cp-segment-width', selected.offsetWidth + 'px');
      track.dataset.segmentReady = '';
    }
  }

  function refresh() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      positionTab();
      updateEstimate();
      positionSegments();
      const gallery = document.querySelector('.cp-gallery');
      if (gallery !== (currentGallery?.gallery ?? null)) mountGallery(gallery);
    });
  }

  new MutationObserver(refresh).observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['aria-current', 'aria-checked', 'data-estimate-inr'],
  });
  for (const event of ['pointerover', 'pointerout', 'focusin', 'focusout']) {
    document.addEventListener(event, (change) => {
      if (change.target.closest(navSelector)) refresh();
    });
  }
  addEventListener('resize', refresh);
  document.fonts.ready.then(refresh);
  customElements.whenDefined('number-flow').then(refresh);
  refresh();
})();
