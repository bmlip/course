# Summary
This file describes the infrastructure powering the site. In summary, we have:
- A GitHub action that runs on every commit to `main`. It generates the static HTML content.
- GitHub Pages: this serves all static HTML content on the domain https://bmlip.github.io/course/.
- PR test: a GitHub action that run on every PR to run some automatic checks (broken URLs, no cell errors, etc).
- Slider server: this is a live Julia process running on a 32GB linux server (hosted by SURF Research Cloud). The Julia process runs the PlutoSliderServer.jl server. It adds interactivity on top of the static HTML content (so you can move sliders and see plots update). It works as an API server (available at https://surfer.bmlip.nl/) that the main static site uses to request interactive content. If this site is down, the static lectures are still live, without interactiity.

> [!HINT]
> 
> _Good luck, you got this! You will need some passwords, keys, etc. Fons sent them to Dmitry and Wouter Kouw in an email dated 23 dec 2026. Ciao!_
> 
> _-fons_


# GitHub Action 1: Static export
> Workflow file is at `.github/workflows/ExportPluto.yaml`.

We have a GHA that runs for every commit to `main`. It runs all the notebooks using Pluto, generates a static html file for every notebook and publishes the output folder as our GitHub Pages website.

The action uses caching: if a notebook file is exactly the same (same file hash), then the notebook does not run, and the previous result is reused.

## Github pages
This action creates a folder of HTML files and assets. When the action is done, it force-pushes this folder into the branch `gh-pages`. We then have github pages set up to serve all content from the `gh-pages` branch as a static server, available at https://bmlip.github.io/course/ .

This uses [**PlutoSliderServer.jl**](https://github.com/JuliaPluto/PlutoSliderServer.jl).





# GitHub Action 2: PR test
> Workflow file is at `.github/workflows/NotebookDifference.yaml`.

We have a GitHub action that runs on every PR commit. It runs the modified notebooks, and checks for unexpected changes compared to the `main` branch.

You can see the result as a "Check" on every PR.

This uses [**PlutoNotebookComparison.jl**](https://github.com/JuliaPluto/PlutoNotebookComparison.jl).



The URL check is very fragile. This is because URLs are quite fragile, and we use many URLs to many different services. If you check all of them at the same time, there is a pretty good chance that one of the sites is temporarily down, or that one of the URLs actually broke.



# Slider server (for live `@bind` interaction)
_This whole part is optional, the website will work without it. It just won't be interactive._

> Configuration files available at:
> - in this repository: `pluto-deployment-environment/PlutoDeployment.toml`
> - on the server:
>     - service file: `/etc/systemd/system/pluto-server.service`
>     - startup file (used by the service): `/usr/local/bin/pluto-slider-server.sh`
>     - The systemd service is called `pluto-server` and you can read logs using `sudo journalctl --pager-end -u pluto-server`
> 
> Access to the server is described below. (SSH key)

We are running a PlutoSliderServer (PSS) to support live instant interactions with `@bind` on the website. This is also used by computationalthinking.mit.edu and featured.plutojl.org. Read the PSS README.md to learn more!

> [!NOTE]  
> 🌸🌸 This setup is exactly as described in the PSS documentation sample setup (currently available at https://github.com/JuliaPluto/PlutoSliderServer.jl/wiki/Sample-setup-2). **Read that guide to learn how this server is set up. 🌸🌸**

## SURF server
The server is hosted on **SURF Research Cloud**, they provided Fons with credits an account. Our contact is Han Verbiesen (who is retiring soon), Remco Fugers and Alain van Hoof from the TUe HPC lab (tell them that you work with Fons). 


### Access
To access the server, you need the SSH key file from Fons. They are in his `"Passwords and secrets from fons.md"` file. This explains how to access the `fplasvande` account, which is where the files live and the systemd services run.

### Services
The PSS process run on a systemd process `/etc/systemd/system/pluto-server.service`. See PSS documentation.


### Set up a new SURF server?
If you need to set up a new server: On the SURF dashboard: you need these things (create in this order):
- Account access (need to request this), Collaborative Organisation (we have one called "BIASLab BMLIP course development (Pluto.jl, Julia)") and a Wallet with credits.
- A reserved IP address. Currently `145.38.187.167`
- A Workspace: I used "Ubuntu SUDO", 4 core 32GB RAM, linked to the reserved IP.


## Domain `bmlip.nl`
Remember: you can read the lecture html contents on one site (`https://bmlip.github.io/course/`), but the PSS server runs on another site. The JavaScript from Pluto on the main site makes dynamic requests to the PSS site, for interactivity. Requests like: "If I move this slider to 23, then how would that affect the cell outputs?". If the PSS server is down, the lectures still work, but no interactivity is being served.

The PSS server runs on HTTP, but to request from it dynamically, we need https. To get https we need a web domain for PSS, not just an ip address. Easiest is to use cloudflare for DNS, and use the cloudflare Proxy (orange cloud in DNS settings) on an A domain. 

Currently, I set up an A record on the DNS of bmlip.nl (cloudflare), so now we have:

https://surfer.bmlip.nl// -> http://145.38.187.167/

The cloudflare account was registered on Fons's private email address. See the email from fons on 23 dec 2026 to get access.


## Setup
**The current setup is exactly the "Sample setup" from the PSS readme, see note above.**

The sample PSS setup works perfectly. The port 8080 is not available outside firewall, so we have an nginx proxy from port 8080 -> 80 (also from the PSS readme sample instructions).


# Logging
We have a [Cockpit](https://cockpit-project.org/) dashboard for telemetry. This is an open source linux inspection site. You can visit it at http://surfer-dashboard.bmlip.nl/ (tell your browser that the insecure HTTP connection is fine), you need the login details from the `"Passwords and secrets from fons.md"` file.

# nginx
We use nginx to run multiple services together on this server. You can read the nginx configuration (on the server) to see what is being routed.