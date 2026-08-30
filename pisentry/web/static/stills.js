/* Stills page: submit the filter form as you change it.
 *
 * The form is a plain GET form that already works on its own; this only saves
 * the extra click on the Filter button. Deliberately the same shape as
 * events.js -- a stills camera is the one most likely to be viewed from a
 * phone on a flaky LAN, so the page must not need the script to work. */

(function () {
  "use strict";
  const form = document.getElementById("still-filters");
  if (!form) return;

  let timer = null;
  form.addEventListener("change", function () {
    window.clearTimeout(timer);
    /* Debounced so ticking two boxes is one navigation, not two. */
    timer = window.setTimeout(function () { form.submit(); }, 250);
  });
})();
