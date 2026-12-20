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
                answer:'Catalog\n1. **Coin** – AED 350 – Silver – 31.1 grams\n2) Second - Gold — AED1,495\n<note>', session_id:'demo', message_id:'test',
                products:coins.map((p, i) => ({...p, img:i === 0 ? '/original.png' : undefined, availability_status:['Out of stock','In stock'][i]})),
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
    assert.equal(q('.bx-list b').textContent, 'Coin');
    assert.equal(q('.bx-list small').textContent, 'Silver · 31.1 grams');
    assert.equal(q('.bx-list li:last-child strong').textContent, 'AED1,495');
    assert.equal(q('.bx-notes').textContent, '<note>');
    assert.equal(q('.bx-notes note'), null);
    cards.forEach((card, i) => {
        const tile = card.querySelector('.bx-tile');
        if (i === 0) assert.equal(tile.querySelector('img').src, 'https://demo.example/original.png');
        else assert.equal(tile.querySelector('img'), null);
        const medal = tile.querySelector('.bx-medal');
        assert.equal(medal.getAttribute('aria-label'), 'Illustration for ' + coins[i].name);
        assert(medal.classList.contains('bx-' + coins[i].material.toLowerCase()));
        assert.equal(medal.querySelector('text:last-child').textContent, String(coins[i].year));
        assert.equal(card.querySelector('.bx-availability').textContent.trim(),
            ['Out of stock','In stock'][i] || 'Availability unconfirmed');
    });
    const sources = q('.bx-response > small');
    assert.equal(sources.querySelectorAll('a').length, 2);
    assert.equal(sources.textContent.match(/wikipedia.org/gi).length, 1);
    q('[data-feedback=Yes]').click();
    await flush();
    assert.match(q('.bx-feedback').textContent, /Could not save/);
    q('[data-feedback=Yes]').click();
    await flush();
    assert.match(q('.bx-feedback [role=status]').textContent, /Thank you for the feedback/);
    console.log('PASS formatted replies, catalog images, availability, grouped sources and feedback');
})().finally(() => w.close());
