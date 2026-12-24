(() => {
  const wheel = document.querySelector('.cp-works-wheel');
  if (!wheel || wheel.dataset.ready !== undefined) return;
  wheel.dataset.ready = '';
  const cards = [...wheel.querySelectorAll('.cp-wheel-card')];
  const links = [...wheel.querySelectorAll('.cp-wheel-index button')];
  const details = [...wheel.querySelectorAll('[data-model-detail]')];
  const controls = wheel.querySelector('.cp-wheel-controls');
  const previous = controls.querySelector('[data-wheel-step="-1"]');
  const next = controls.querySelector('[data-wheel-step="1"]');
  const last = cards.length - 1;
  const wheelDelayMs = 370;
  const dragStepPx = 52;
  let active = 0;
  let opened = false;
  let lastTurn = -Infinity;
  let dragOrigin = null;
  let dragged = false;

  function show(index, open = true) {
    active = Math.max(0, Math.min(last, index));
    opened = open;
    wheel.toggleAttribute('data-open', open);
    controls.hidden = !open;
    previous.disabled = active === 0;
    next.disabled = active === last;
    cards.forEach((card, i) => {
      const offset = i - active;
      const current = open && i === active;
      card.style.setProperty('--offset', offset);
      card.style.setProperty('--bow', (-9 * offset ** 2) + 'px');
      card.toggleAttribute('data-near', Math.abs(offset) <= 2);
      card.tabIndex = !open || current ? 0 : -1;
      for (const button of [card, links[i]]) {
        if (current) button.setAttribute('aria-current', 'true');
        else button.removeAttribute('aria-current');
      }
      details[i].hidden = !current;
    });
  }

  function turn(direction) {
    show(opened ? active + direction : active);
  }

  wheel.addEventListener('wheel', (event) => {
    if (event.ctrlKey || Math.abs(event.deltaY) < Math.abs(event.deltaX) || !event.deltaY) return;
    const direction = Math.sign(event.deltaY);
    if (opened && (active + direction < 0 || active + direction > last)) return;
    event.preventDefault();
    if (performance.now() - lastTurn < wheelDelayMs) return;
    lastTurn = performance.now();
    turn(direction);
  }, { passive: false });

  wheel.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || event.target.closest('.cp-wheel-controls, .cp-wheel-index, a')) return;
    dragOrigin = event.clientY;
    dragged = false;
  });
  wheel.addEventListener('pointermove', (event) => {
    if (dragOrigin === null) return;
    const distance = dragOrigin - event.clientY;
    if (Math.abs(distance) < dragStepPx) return;
    if (!dragged) wheel.setPointerCapture(event.pointerId);
    dragged = true;
    dragOrigin = event.clientY;
    turn(Math.sign(distance));
  });
  for (const event of ['pointerup', 'pointercancel', 'pointerleave']) {
    wheel.addEventListener(event, () => { dragOrigin = null; });
  }

  wheel.addEventListener('click', (event) => {
    const button = event.target.closest('button');
    if (!button || (dragged && event.detail && button.matches('.cp-wheel-card'))) return;
    if (button.hasAttribute('data-wheel-reset')) {
      show(active, false);
      wheel.focus({ preventScroll: true });
    } else if (button.dataset.model !== undefined) {
      show(Number(button.dataset.model));
    } else if (button.dataset.wheelStep !== undefined) {
      turn(Number(button.dataset.wheelStep));
      if (button.disabled) wheel.focus({ preventScroll: true });
    }
  });

  wheel.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && opened) {
      show(active, false);
    } else if (['ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowLeft'].includes(event.key)) {
      turn(['ArrowDown', 'ArrowRight'].includes(event.key) ? 1 : -1);
    } else {
      return;
    }
    event.preventDefault();
    wheel.focus({ preventScroll: true });
  });

  wheel.hidden = false;
})();
