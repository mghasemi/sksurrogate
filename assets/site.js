/* Shared site behaviour: Products switcher, copy buttons. No dependencies. */
(function () {
  // Products switcher: button toggles the panel; hover is an enhancement for
  // fine pointers only. aria-expanded is the single source of truth.
  var prod = document.getElementById('prod');
  if (prod) {
    var btn = prod.querySelector('.prodbtn');
    var t1, t2;
    var fine = window.matchMedia && window.matchMedia('(hover:hover) and (pointer:fine)').matches;
    function open() {
      clearTimeout(t2);
      prod.classList.add('open');
      btn.setAttribute('aria-expanded', 'true');
    }
    function close() {
      clearTimeout(t1);
      prod.classList.remove('open');
      btn.setAttribute('aria-expanded', 'false');
    }
    function hoverOpen() { if (!fine) return; clearTimeout(t2); t1 = setTimeout(open, 120); }
    function hoverClose() {
      if (!fine) return;
      clearTimeout(t1);
      t2 = setTimeout(function () {
        if (!prod.contains(document.activeElement)) close();
      }, 260);
    }
    prod.addEventListener('pointerenter', hoverOpen);
    prod.addEventListener('pointerleave', hoverClose);
    btn.addEventListener('click', function (e) {
      e.preventDefault();
      btn.getAttribute('aria-expanded') === 'true' ? close() : open();
    });
    prod.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && prod.classList.contains('open')) {
        close();
        btn.focus();
      }
    });
    document.addEventListener('pointerdown', function (e) {
      if (!prod.contains(e.target)) close();
    });
    prod.addEventListener('focusout', function (e) {
      if (!prod.contains(e.relatedTarget)) close();
    });
  }

  // Copy buttons / kbd controls: copy the text of the element named by
  // data-copy-target and give brief feedback.
  function copyFrom(el) {
    var target = document.getElementById(el.dataset.copyTarget);
    if (!target || !navigator.clipboard) return;
    navigator.clipboard.writeText(target.textContent).then(function () {
      var old = el.textContent;
      el.textContent = 'copied ✓';
      setTimeout(function () { el.textContent = old; }, 1400);
    }).catch(function () {});
  }
  document.querySelectorAll('[data-copy-target]').forEach(function (el) {
    el.addEventListener('click', function () { copyFrom(el); });
    if (el.getAttribute('role') === 'button') {
      el.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          copyFrom(el);
        }
      });
    }
  });
})();
