FROM nginx:alpine

# Copy our nginx config
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy static site
COPY . /usr/share/nginx/html

EXPOSE 80
