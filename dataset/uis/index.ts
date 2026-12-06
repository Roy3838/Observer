// Every UI in the dataset, one spec per demo page.

import type { UiSpec } from '../lib/spec.ts';
import ad_banner from './ad_banner.ts';
import aftereffects_queue from './aftereffects_queue.ts';
import airbnb_inbox from './airbnb_inbox.ts';
import androidstudio_build from './androidstudio_build.ts';
import ansys_mechanical from './ansys_mechanical.ts';
import app_rollout from './app_rollout.ts';
import argocd_sync from './argocd_sync.ts';
import bambu_print from './bambu_print.ts';
import banner_classes from './banner_classes.ts';
import bigquery_query from './bigquery_query.ts';
import capcut_render from './capcut_render.ts';
import cargo_build from './cargo_build.ts';
import claude_code from './claude_code.ts';
import claude_cowork from './claude_cowork.ts';
import cloudformation_stack from './cloudformation_stack.ts';
import colab_training from './colab_training.ts';
import comfyui_queue from './comfyui_queue.ts';
import comsol_study from './comsol_study.ts';
import dataannotation_runs from './dataannotation_runs.ts';
import dmv_appointments from './dmv_appointments.ts';
import docker_build from './docker_build.ts';
import drawing_progress from './drawing_progress.ts';
import drive_upload from './drive_upload.ts';
import ebay_auction from './ebay_auction.ts';
import explorer_copy from './explorer_copy.ts';
import fake_download from './fake_download.ts';
import fake_github_workflow from './fake_github_workflow.ts';
import fake_render from './fake_render.ts';
import fake_simulation from './fake_simulation.ts';
import findmy_map from './findmy_map.ts';
import focus_session from './focus_session.ts';
import fusion360_assembly from './fusion360_assembly.ts';
import gitlab_pipeline from './gitlab_pipeline.ts';
import gmail_inbox from './gmail_inbox.ts';
import google_meet from './google_meet.ts';
import grafana_dashboard from './grafana_dashboard.ts';
import home_assistant from './home_assistant.ts';
import k9s_pods from './k9s_pods.ts';
import linux_update from './linux_update.ts';
import lmstudio_download from './lmstudio_download.ts';
import macos_battery from './macos_battery.ts';
import maya_render from './maya_render.ts';
import mercadolibre_envio from './mercadolibre_envio.ts';
import nuke_render from './nuke_render.ts';
import nvtop_gpu from './nvtop_gpu.ts';
import outlook_inbox from './outlook_inbox.ts';
import passport_status from './passport_status.ts';
import pokemon_battle from './pokemon_battle.ts';
import restock from './restock.ts';
import shopify_orders from './shopify_orders.ts';
import site_down from './site_down.ts';
import slack_mentions from './slack_mentions.ts';
import steam_download from './steam_download.ts';
import terminal_errors from './terminal_errors.ts';
import ticketmaster_queue from './ticketmaster_queue.ts';
import tradingview_btc from './tradingview_btc.ts';
import twitch_chat from './twitch_chat.ts';
import ubereats_tracking from './ubereats_tracking.ts';
import united_flight from './united_flight.ts';
import unreal_render from './unreal_render.ts';
import valorant_queue from './valorant_queue.ts';
import vercel_deploy from './vercel_deploy.ts';
import visa_portal from './visa_portal.ts';
import wandb_run from './wandb_run.ts';
import whatsapp_web from './whatsapp_web.ts';
import windows_update from './windows_update.ts';
import workday from './workday.ts';
import youtube_studio from './youtube_studio.ts';

export const UIS: UiSpec[] = [
  // Batch 1 (pilot)
  ansys_mechanical, gitlab_pipeline, gmail_inbox,
  // Batch 2
  aftereffects_queue, colab_training, dataannotation_runs, comsol_study, unreal_render,
  maya_render, nuke_render, steam_download, drive_upload, cargo_build,
  // Batch 3
  capcut_render, fusion360_assembly, fake_github_workflow, site_down, dmv_appointments,
  restock, ticketmaster_queue, airbnb_inbox, ubereats_tracking, valorant_queue,
  // Batch 4
  findmy_map, tradingview_btc, google_meet, whatsapp_web, docker_build,
  vercel_deploy, argocd_sync, wandb_run, cloudformation_stack, androidstudio_build,
  // Batch 5
  ebay_auction, passport_status, visa_portal, macos_battery, linux_update, claude_code,
  bigquery_query, youtube_studio, app_rollout, ad_banner, focus_session,
  // Batch 6
  fake_download, fake_render, fake_simulation, claude_cowork, drawing_progress,
  pokemon_battle, shopify_orders, terminal_errors, twitch_chat, workday,
  // v2: new UIs for variety, built from researched evidence (2026-12-05)
  bambu_print, grafana_dashboard, home_assistant, comfyui_queue, lmstudio_download, nvtop_gpu, slack_mentions, k9s_pods, banner_classes, mercadolibre_envio, united_flight, windows_update, explorer_copy, outlook_inbox,
];
