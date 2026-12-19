// Run from the repository root with Node.js and jsdom installed.
const { JSDOM } = require('jsdom');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const coins = JSON.parse(fs.readFileSync('data/products.json'));
const source = {title:'wikipedia.org', url:'https://example.org/article'};
let votes = 0;
const {window: w} = new JSDOM(fs.readFileSync('frontend/chat.html', 'utf8'), {
    url:'https://demo.example/', runScripts:'dangerously', pretendToBeVisual:true,
    beforeParse(window) {
        window.fetch = async (url, options) => {
            if (url.endsWith('/feedback')) {
                assert.equal(JSON.parse(options.body).helpful, true);
                votes++;
                return {ok:true, json:async () => ({saved:votes === 2})};
            }
            return {ok:true, json:async () => ({
                answer:'Catalog', session_id:'demo', message_id:'test',
                products:coins.map((p, i) => ({...p, availability_status:['Out of stock','In stock'][i]})),
                sources:[source, source, {title:'www.Wikipedia.org', url:'https://example.org/other'}]
            })};
        };
    }
});
const q = selector => w.document.querySelector(selector);
const flush = () => new Promise(resolve => setTimeout(resolve, 50));
(async () => {
    q('#message').value = 'Show coins';
    q('#message').dispatchEvent(new w.KeyboardEvent('keydown', {key:'Enter', bubbles:true}));
    await flush();
    const cards = [...w.document.querySelectorAll('.bx-result')];
    assert.equal(cards.length, coins.length);
    const designs = cards.map((card, i) => {
        const svg = card.querySelector('.bx-medal');
        assert(svg.getAttribute('aria-label').includes(coins[i].name));
        assert.equal(card.querySelector('.bx-availability').textContent.trim(),
            ['Out of stock','In stock'][i] || 'Availability unconfirmed');
        svg.removeAttribute('aria-label');
        svg.querySelector('title').remove();
        return svg.outerHTML;
    });
    assert.equal(new Set(designs).size, coins.length);
    const sources = q('.bx-response small');
    assert.equal(sources.querySelectorAll('a').length, 2);
    assert.equal(sources.textContent.match(/wikipedia.org/gi).length, 1);
    q('[data-feedback=Yes]').click();
    await flush();
    assert.match(q('.bx-feedback').textContent, /Could not save/);
    q('[data-feedback=Yes]').click();
    await flush();
    assert.match(q('.bx-feedback [role=status]').textContent, /Your feedback was saved/);
    console.log('PASS catalog illustrations, availability, grouped sources and feedback');
})().finally(() => w.close());
