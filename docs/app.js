(function () {
  var root = document.documentElement;
  var tbtn = document.getElementById('theme');
  if (tbtn) tbtn.addEventListener('click', function () {
    var dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch (e) {}
  });
  document.querySelectorAll('.copy').forEach(function (b) {
    b.addEventListener('click', function () {
      var text = b.parentNode.querySelector('pre').innerText;
      (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(function () {
        b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400);
      }, function () { b.textContent = 'Select & copy'; });
    });
  });
  document.querySelectorAll('.install-box').forEach(function (box) {
    var tabs = box.querySelectorAll('.tab'), panes = box.querySelectorAll('.pane');
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () {
        tabs.forEach(function (x, j) { x.classList.toggle('on', j === i); x.setAttribute('aria-selected', j === i ? 'true' : 'false'); });
        panes.forEach(function (p, j) { p.hidden = j !== i; });
      });
    });
  });
  var q = document.getElementById('q'), grid = document.getElementById('grid');
  if (!grid) return;
  var cards = Array.prototype.slice.call(grid.children);
  var chips = Array.prototype.slice.call(document.querySelectorAll('.chip[data-cat]'));
  var cat = '';
  function apply() {
    var terms = (q ? q.value : '').toLowerCase().split(/\s+/).filter(Boolean);
    var shown = 0;
    cards.forEach(function (c) {
      var ok = (!cat || c.dataset.cat === cat) && terms.every(function (t) { return c.dataset.s.indexOf(t) >= 0; });
      c.hidden = !ok;
      if (ok) shown++;
    });
    var empty = document.getElementById('none');
    if (empty) empty.hidden = shown > 0;
  }
  if (q) q.addEventListener('input', apply);
  chips.forEach(function (ch) {
    ch.addEventListener('click', function () {
      cat = ch.dataset.cat;
      chips.forEach(function (x) { x.classList.toggle('on', x === ch); });
      apply();
    });
  });
})();
