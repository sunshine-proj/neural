/*
 * Small helpers for building SVG and HTML elements.
 *
 * The viewer draws with plain DOM calls, so it needs no libraries and no
 * build step.
 */

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

/*
 * Create an SVG element.
 *
 * Purpose: shorter than createElementNS at every call site.
 *
 * Parameters:
 *   name       - tag name, such as "line"
 *   attributes - object of attribute names and values
 *   parent     - element to append to, or null
 *
 * Returns: the new element.
 */
function svgElement(name, attributes = {}, parent = null) {
    const element = document.createElementNS(SVG_NAMESPACE, name);
    for (const [key, value] of Object.entries(attributes))
        element.setAttribute(key, value);
    if (parent)
        parent.appendChild(element);
    return element;
}

/*
 * Remove all children of an element.
 *
 * Purpose: redraw a view from scratch when a new file is loaded.
 *
 * Parameters:
 *   element - element to empty
 */
function clearElement(element) {
    while (element.firstChild)
        element.removeChild(element.firstChild);
}

/*
 * Format a number for display.
 *
 * Purpose: one rule for every readout, so numbers look alike everywhere.
 *
 * Parameters:
 *   value  - number, or null for "not recorded"
 *   digits - significant digits
 *
 * Returns: the text, or an em dash for null.
 */
function formatNumber(value, digits = 3) {
    if (value === null || value === undefined)
        return "—";
    return Number(value.toPrecision(digits)).toString();
}
