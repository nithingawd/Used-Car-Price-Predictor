(() => {
  if (window.carPriceMotion) return;
  window.carPriceMotion = true;

  const navSelector = '[data-testid="stTopNav"]';
  const linkSelector = '[data-testid="stTopNavLink"]';
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let scheduled = false;
  let currentGallery;
  let estimateFlow;
  let estimatePath;

  function positionTab() {
    const nav = document.querySelector(navSelector);
    if (!nav) return;
    const link = nav.querySelector(linkSelector + ':hover')
      || nav.querySelector(linkSelector + ':focus-visible')
      || nav.querySelector(linkSelector + '[aria-current="page"]');
    if (!link) return;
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
    const controls = gallery.querySelector('.cp-gallery-controls');
    const play = controls.querySelector('[data-play]');
    let index = 0;
    let playing = !motion.matches;
    let timer;

    function show(step) {
      slides[index].hidden = true;
      index = (index + step + slides.length) % slides.length;
      slides[index].hidden = false;
    }

    function resetTimer() {
      clearInterval(timer);
      play.textContent = playing ? 'Pause' : 'Play';
      if (playing && !gallery.matches(':hover, :focus-within') && !document.hidden) {
        timer = setInterval(() => show(1), 5200);
      }
    }

    controls.addEventListener('click', (event) => {
      const button = event.target.closest('button');
      if (!button) return;
      if (button === play) playing = !playing;
      else show(Number(button.dataset.step));
      resetTimer();
    });
    for (const event of ['pointerenter', 'pointerleave', 'focusin', 'focusout']) {
      gallery.addEventListener(event, () => requestAnimationFrame(resetTimer));
    }
    document.addEventListener('visibilitychange', resetTimer);
    currentGallery = {
      gallery,
      stop() {
        clearInterval(timer);
        document.removeEventListener('visibilitychange', resetTimer);
      },
    };
    controls.hidden = false;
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

  function refresh() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      positionTab();
      updateEstimate();
      const gallery = document.querySelector('.cp-gallery');
      if (gallery !== (currentGallery?.gallery ?? null)) mountGallery(gallery);
    });
  }

  new MutationObserver(refresh).observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['aria-current'],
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
