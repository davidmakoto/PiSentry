/* Events page: submit the filter form as you change it.
 *
 * The form is a plain GET form that already works on its own; this only saves
 * the extra click on the Filter button. */

(function () {
  "use strict";
  const form = document.getElementById("event-filters");
  if (!form) return;

  let timer = null;
  form.addEventListener("change", function () {
    window.clearTimeout(timer);
    /* Debounced so ticking two boxes is one navigation, not two. */
    timer = window.setTimeout(function () { form.submit(); }, 250);
  });
})();
