import requests
from bs4 import BeautifulSoup
import csv
import time
from urllib.parse import urljoin

def get_soup(url, max_retries=3, delay=2):
    for attempt in range(max_retries):
        try:
            response = requests.get(url)
            response.raise_for_status()
            return BeautifulSoup(response.text, 'html.parser')
        except requests.exceptions.RequestException:
            if attempt < max_retries - 1:
                time.sleep(delay)
            else:
                return None

def news_list(soup, base_url="https://www.sports.ru"):
    news_items = []
    if not soup:
        return news_items

    paragraphs = soup.find_all('p')

    for p in paragraphs:
        link_tag = p.find('a', class_='short-text') or p.find('a', href=True)
        time_span = p.find('span', class_='time')

        if link_tag and link_tag.get('href'):
            href = link_tag['href']
            if not href.startswith('/automoto/') or '#comments' in href:
                continue

            title = link_tag.get_text(strip=True)
            title = ' '.join(title.split())
            full_url = urljoin(base_url, href)
            news_time = time_span.get_text(strip=True) if time_span else ''

            news_items.append({
                'url': full_url,
                'title': title,
                'time': news_time
            })

    return news_items

def news_page(soup):
    if not soup:
        return ""

    paragraphs = soup.find_all('p', class_='sb-paragraph sb-paragraph--regular')

    if not paragraphs:
        filtered_paragraphs = []
        for p in soup.find_all('p'):
            if p.find_parent('div', class_='comments-block') or p.find_parent('nav'):
                continue
            text = p.get_text(strip=True)
            if text and len(text) > 20 and not text.startswith(('Опубликовал:', 'Источник:', 'Теги:')):
                filtered_paragraphs.append(p)
        paragraphs = filtered_paragraphs

    news_parts = []
    for p in paragraphs:
        p_text = ''
        for content in p.contents:
            if isinstance(content, str):
                p_text += content
            else:
                tag_text = content.get_text()
                if p_text and not p_text[-1].isspace() and tag_text and not tag_text[0].isspace():
                    p_text += ' '
                p_text += tag_text
                next_content = content.next_sibling
                if next_content and isinstance(next_content, str) and next_content and not next_content[0].isspace():
                    p_text += ' '

        p_text = ' '.join(p_text.split())
        if p_text:
            news_parts.append(p_text)

    return ' '.join(news_parts)

def sports_crawler(total_news=1500, output_file='sports_news.csv'):
    base_url = "https://www.sports.ru/automoto/news/"
    page = 1

    all_news = []
    news_counter = 1
    seen_urls = set()

    with open(output_file, 'w', newline='', encoding='utf-8-sig') as csvfile:
        fieldnames = ['Номер', 'Заголовок', 'Текст новости']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        while news_counter <= total_news:
            if page == 1:
                url = base_url
            else:
                url = f"{base_url}?page={page}"

            list_soup = get_soup(url)
            if not list_soup:
                page += 1
                continue

            news_on_page = news_list(list_soup)
            if not news_on_page:
                break

            for news_item in news_on_page:
                if news_counter > total_news:
                    break

                if news_item['url'] in seen_urls:
                    continue

                seen_urls.add(news_item['url'])

                news_soup = get_soup(news_item['url'])
                if not news_soup:
                    continue

                news_text = news_page(news_soup)

                writer.writerow({
                    'Номер': news_counter,
                    'Заголовок': news_item['title'],
                    'Текст новости': news_text
                })

                all_news.append({
                    'Номер': news_counter,
                    'Заголовок': news_item['title'],
                    'Текст новости': news_text
                })

                news_counter += 1
                time.sleep(0.2)

            page += 1
    return all_news

sports_crawler()